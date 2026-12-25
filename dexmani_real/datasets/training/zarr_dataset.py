import math
from pathlib import Path
import numpy as np
import zarr
from dexmani_real import SCHEMA_VERSION
from dexmani_real.actions import ACTION_FIELDS, TRAINING_ACTION_SEMANTICS
from dexmani_real.datasets.raw.reader import discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError, interruption_reason, require_raw
from dexmani_real.kinematics import robot_model
from dexmani_real.observations import spec as obs
from dexmani_real.utils import reject_if, require, same_control_period

# 固定导出顺序，避免命令行参数顺序影响数据清单。模型输入顺序由检查点决定。
FEATURE_FIELDS = ("joint_state", *ACTION_FIELDS, *(k for k in obs.OBSERVATION_FIELDS if k != "joint_state"))

SUPERVISION_SOURCES = {"human": {"teleop": b"teleop", "dagger_intervention": b"expert"}, "policy": {"policy_rollout": b"policy"}}

def select_episodes(source, *, sessions, include):
    episodes = {} if source is None else {p.name: p for p in discover_episode_dirs(source)}
    names = set()
    for name, root in sessions:
        if not name.strip() or name in (".", "..") or "/" in name or "\0" in name or name in names:
            raise ValueError(f"invalid or duplicate session name: {name!r}")
        names.add(name)
        for episode in discover_episode_dirs(root):
            episodes[f"{name}/{episode.name}"] = episode
    requested = set(include) if include is not None else episodes.keys()
    require(requested, "export has no selected episodes")
    if unknown := requested - episodes.keys():
        raise ValueError(f"unknown source ID(s): {sorted(unknown)}")
    selected = {key: path for key, path in episodes.items() if key in requested}
    entries: dict[Path, str] = {}  # 即便只选中了一个别名，也不能同时把同一轮视为已排除。
    for name, path in episodes.items():
        other = entries.setdefault(path.resolve(), name)
        if other != name and (name in selected or other in selected):
            raise ValueError(f"duplicate Raw directory: {other} and {name}")
    return selected, episodes.keys() - requested

def resolve_fields(fields, *, repaired_hoi, reviewed_prefixes):
    selected = set(fields)
    require(selected and selected.issubset(FEATURE_FIELDS), "invalid export fields")
    require(not repaired_hoi or "object_pointcloud" in selected, "--repaired-hoi requires object_pointcloud")
    require(not reviewed_prefixes or not repaired_hoi, "--repaired-hoi can use frames outside --reviewed-prefix")
    return tuple(name for name in FEATURE_FIELDS if name in selected)

def select_training_rows(reader, source, *, supervision, reviewed_stop):
    """观测导出可省略动作回执。DAgger 始终限定专家实际控制的区间。"""
    collection = source["collection_source"]
    dagger = collection == "dagger_intervention"
    issue = interruption_reason(source)
    if reviewed_stop is None:
        reject_if(issue, f"{issue}. Review the complete prefix before selecting it", RawDataError)
    else:
        require(issue and type(reviewed_stop) is int and 0 < reviewed_stop <= reader.num_ticks, "invalid reviewed prefix")
        failure = source["failure_tick"]
        require_raw(failure is None or reviewed_stop <= failure, "reviewed prefix crosses a failed submission")
    if supervision is None and not dagger:
        reasons = np.full(reader.num_ticks, "", "U48")
    else:
        owner = SUPERVISION_SOURCES[supervision or "human"].get(collection)
        require_raw(owner is not None, f"{collection} is outside --supervision {supervision}")
        reasons = reader.rejection.copy()
        reasons[(reasons == "") & (reader.actions["source"] != owner)] = "other_owner"
    if reviewed_stop is not None:
        reasons[reviewed_stop:] = "outside_prefix"
    if dagger:
        source["expert_ratio"] = float(np.mean(reasons == ""))  # 分母含未对齐的拍，避免专家占比随相机模态变化。
    return reasons

STORAGE_CHUNK_BYTES, STORAGE_CHUNK_MAX_ROWS = 1024 * 1024, 128

CANONICAL_FORMAT = "dexmani.real.canonical"

def check_episode_layout(root, arrays, camera, reader):
    attrs = root.attrs
    require_raw(reader.task_label == attrs["task_name"] and same_control_period(1 / reader.control_hz, attrs["dt"]),
                "task or dt mismatch")
    if "depth" in arrays:
        same = math.isclose(camera.require_depth().scale_m, attrs["depth_scale_m_per_unit"], rel_tol=1e-6)
        require_raw(same, "depth_scale_m_per_unit must be uniform")
    for name in arrays.keys() & {"rgb", "depth"}:
        require_raw(arrays[name].shape[1:3] == (camera.color.height, camera.color.width), f"inconsistent {name} shape")

def create_store(staging, block, camera, reader):
    root = zarr.group(store=zarr.DirectoryStore(str(staging)), overwrite=True)
    attrs = {"format": CANONICAL_FORMAT, "schema_version": SCHEMA_VERSION, "dt": 1.0 / reader.control_hz}
    attrs.update(task_name=reader.task_label, action_space="joint")
    if block.keys() & ACTION_FIELDS:
        attrs.update(TRAINING_ACTION_SEMANTICS)
    if "fingertip_xyz" in block:
        attrs["fingertip_link_names"] = list(robot_model.XHAND_FINGERTIP_LINK_NAMES)
    if block.keys() & {"rgb", "depth"}:
        attrs["image_geometry"] = "pinhole"
    if "depth" in block:
        attrs["depth_scale_m_per_unit"] = camera.require_depth().scale_m
    root.attrs.update(attrs)
    data, arrays = root.create_group("data"), {}
    compressor = zarr.get_codec({"id": "zstd", "level": 3})
    for name, values in block.items():
        shape, row_bytes = values.shape[1:], values.nbytes // len(values)
        chunk_rows = max(1, min(STORAGE_CHUNK_MAX_ROWS, STORAGE_CHUNK_BYTES // row_bytes))
        arrays[name] = data.create_dataset(name, shape=(0, *shape), chunks=(chunk_rows, *shape), dtype=values.dtype,
                                           compressor=compressor)
    return root, arrays

def holdout_ids(path) -> set[str]:
    root = zarr.open_group(str(Path(path).expanduser()), mode="r")
    attrs = root.attrs
    if attrs.get("format") != CANONICAL_FORMAT or attrs.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path} 需要 Real v{SCHEMA_VERSION} Zarr")
    sources, names = attrs["source_metadata"], attrs["source_episodes"]
    require(sources and set(names) == sources.keys(), "invalid holdout sources")
    # 同一轮可有多段。两份来源清单同时截短时，仍需用实际段数交叉核对。
    ends = root["meta/episode_ends"]
    require(len(names) == len(attrs["source_row_ranges"]) and ends.shape == (len(names), ), "invalid holdout segments")
    ids = {source["episode_id"] for source in sources.values()}
    require(len(ids) == len(sources) and all(isinstance(i, str) and i for i in ids), "invalid Raw identities")
    return ids
