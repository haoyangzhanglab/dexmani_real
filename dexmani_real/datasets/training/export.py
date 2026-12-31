import os
from pathlib import Path
from tempfile import TemporaryDirectory
from dexmani_real.actions import ACTION_SPECS
from dexmani_real.datasets.raw.reader import RawEpisodeReader, discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.datasets.training.quality import SUPERVISION_SOURCES, sample_age_limits, training_rows
from dexmani_real.datasets.training.zarr_store import TrainingZarrWriter, holdout_ids
from dexmani_real.observations.features import ObservationFeatures
from dexmani_real.observations.spec import OBSERVATION_FIELDS, ObservationSpec
from dexmani_real.utils import logger, reject_if, require
from dexmani_real.utils.io import publish, write_json

DEFAULT_SUPERVISION = "human"

# 命令行帮助将关节状态和动作列在最前面。
FEATURE_FIELDS = ("joint_state", *ACTION_SPECS, *(k for k in OBSERVATION_FIELDS if k != "joint_state"))

def select_episodes(source, *, sessions, include):
    episodes = {} if source is None else {path.name: path for path in discover_episode_dirs(source)}
    session_names = {".", ".."}
    for name, root in sessions:
        require(
            name.strip() and name not in session_names and "/" not in name and "\0" not in name,
            f"invalid session {name!r}",
        )
        session_names.add(name)
        for path in discover_episode_dirs(root):
            episodes[f"{name}/{path.name}"] = path

    excluded = set()
    if include is not None:
        requested = set(include)
        if unknown := requested - episodes.keys():
            raise ValueError(f"unknown source ID(s): {sorted(unknown)}")
        excluded = episodes.keys() - requested
        episodes = {name: path for name, path in episodes.items() if name in requested}

    require(episodes, "export has no selected episodes")
    return episodes, excluded

def export_zarr(
    input_root, output_path, runtime,
    *,
    fields, supervision=DEFAULT_SUPERVISION,
    holdout=None, sessions=(), include=None,
):
    target = Path(output_path).expanduser().absolute()
    reject_if(os.path.lexists(target), target, FileExistsError)
    selected, excluded = select_episodes(input_root, sessions=sessions, include=include)

    require(supervision in SUPERVISION_SOURCES, f"unknown supervision mode: {supervision!r}")
    requested = set(fields or ())
    require(requested and requested.issubset(FEATURE_FIELDS), "invalid export fields")
    held_out_ids = holdout_ids(holdout) if holdout is not None else set()

    # 按各自的定义顺序导出，避免命令行参数顺序影响数据清单。
    action_fields = tuple(key for key in ACTION_SPECS if key in requested)
    spec = ObservationSpec(tuple(key for key in OBSERVATION_FIELDS if key in requested), runtime)
    max_age_s = sample_age_limits(runtime)

    target.parent.mkdir(parents=True, exist_ok=True)
    report_path = target.with_name(target.name + ".export_report.json")
    with TemporaryDirectory(
        prefix=f".{target.name}.tmp-", dir=target.parent, ignore_cleanup_errors=True,
    ) as staging:
        writer = TrainingZarrWriter(staging, ObservationFeatures(spec), action_fields)
        decisions = _write_episodes(
            writer, selected,
            excluded=excluded,
            held=held_out_ids,
            supervision=supervision,
            vr_max_age_s=max_age_s["vr"],
            required=include is not None,
        )

        # 指定来源验收失败时也要保留报告，只有完整数据才发布到目标路径。
        rejected = decisions["rejected_episodes"]
        report = dict(
            decisions,
            supervision=supervision,
            accepted_episodes=[row["name"] for row in writer.episodes],
            output=str(target),
            total_frames=writer.total_frames,
            max_sample_age_s=max_age_s,
        )
        write_json(report, report_path)

        logger.info(
            "拒绝 %d 轮，跳过 %d 轮，报告 %s",
            len(rejected), len(decisions["skipped_episodes"]), report_path,
        )
        if rejected and include is not None:
            first = rejected[0]
            raise RawDataError(f"required Raw rejected: {first['episode']}: {first['reason']}")

        manifest = {"supervision": supervision, "holdout_ids": sorted(held_out_ids)}
        segment_lengths = writer.finish(manifest)
        if not segment_lengths:
            issues = rejected or decisions["skipped_episodes"]
            reason = issues[0]["reason"] if issues else "all sources excluded"
            raise RawDataError(f"no Raw sources left after selection: {reason}")
        publish(staging, target)

    logger.info("已发布 %s，共 %d 轮、%d 帧", target, len(segment_lengths), writer.total_frames)
    return dict(
        manifest, **decisions,
        path=str(target),
        total_frames=writer.total_frames,
        segment_lengths=segment_lengths,
    )

def _write_episodes(
    writer, selected, excluded, held,
    *, supervision, vr_max_age_s, required,
):
    """按发现顺序验收。只有写完的来源才占用 episode_id，显式指定的来源不能跳过。"""
    name_by_id: dict[str, str] = {}
    rejected = []
    skipped = []

    for name, path in selected.items():
        reader = None
        try:
            with RawEpisodeReader(path, tactile=writer.features.spec.tactile_fields.values()) as reader:
                episode_id = reader.episode_id
                if episode_id in held:
                    require_raw(not required, "requested source is in the holdout")
                    excluded.add(name)
                    continue
                if previous := name_by_id.get(episode_id):
                    raise RawDataError(f"duplicate Raw episode identity: {previous} ({selected[previous]})")

                raw_ticks = training_rows(reader, supervision, vr_max_age_s=vr_max_age_s)
                if raw_ticks is None:
                    require_raw(not required, "no_expert_intervention")
                    skipped.append({
                        "episode": name,
                        "episode_id": episode_id,
                        "reason": "no_expert_intervention",
                    })
                    continue

                writer.append(name, reader, raw_ticks)
                name_by_id[episode_id] = name

        except RawDataError as exc:
            stamp_ns = exc.timestamp_ns
            if stamp_ns is None and reader and exc.tick is not None and 0 <= exc.tick < reader.num_ticks:
                stamp_ns = int(reader.ticks["control_ns"][exc.tick])
            rejected.append({
                "episode": name,
                "path": str(path),
                "episode_id": reader.episode_id if reader else None,
                "reason": str(exc),
                "device": exc.device,
                "tick": exc.tick,
                "timestamp_ns": stamp_ns,
            })

    return {
        "rejected_episodes": rejected,
        "skipped_episodes": skipped,
        "excluded_episodes": sorted(excluded),
    }
