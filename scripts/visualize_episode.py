import os
import time
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
import numpy as np
import zarr
from dexmani_real.configs.real import XYZRGB_DIM
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import TACTILE_FINGER_ORDER, RawDataError, joint_samples
from dexmani_real.datasets.training.zarr_store import read_episode_index, read_tactile_clock
from dexmani_real.kinematics.robot_model import JOINT_NAMES
from dexmani_real.observations.alignment import ObservationUnavailable, align_observation
from dexmani_real.observations.features import ObservationFeatures
from dexmani_real.observations.object_template import transform_task_points
from dexmani_real.observations.spec import FIXED_OBSERVATION_SHAPES, ObservationSpec
from dexmani_real.ui.cli import ConfigParser, nonnegative_index
from dexmani_real.utils import logger, require, sample_is_fresh

FINGERTIP_COLORS = ((255, 60, 60), (60, 255, 60), (60, 120, 255), (255, 200, 40), (220, 60, 255))
CONTACT_COLORS = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
GEOMETRY_BATCH_SIZE = 64
FINGERS = TACTILE_FINGER_ORDER.split(",")

def print_episode_info(reader):
    source = reader.source_metadata
    print(reader.path, reader.task_label, reader.num_ticks, "ticks @", reader.control_hz, "Hz")
    print(source["collection_source"], source["termination_reason"], ", ".join(reader.recorded_streams))
    if reader.tactile_channels:
        print("触觉通道", ", ".join(reader.tactile_channels))
    recorded = len(reader.stream("overcurrent"))
    if recorded or source["overcurrent_count"]:
        print(f"XHand 过流告警 {source['overcurrent_count']} 次，Raw 窗口内 {recorded} 次")

    if issue := reader.interruption_reason:
        print("本轮不可回放", issue)
        return
    if not reader.replay_ranges:
        print("没有满足回放条件的动作")
    for index, (start, stop) in enumerate(reader.replay_ranges):
        owner = reader.actions["source"][start].decode()
        print(f"回放候选段 {index}  [{start}, {stop})  {owner}")

@contextmanager
def _viewer(name):
    # Rerun 在导入时读取原生日志级别，--info 无需加载它。
    os.environ.setdefault("RUST_LOG", "error")
    import rerun as rr

    rr.init(f"DexMani - {name}", recording_id=f"{name}-{time.time_ns()}")
    try:
        rr.spawn()
        yield rr
    finally:
        rr.disconnect()

def show_episode(reader, runtime):
    max_frames = runtime.viewer.max_frames
    ticks = reader.ticks[:max_frames]
    states = {
        name: joint_samples(reader.stream(name), ticks[f"{name}_sequence"])
        for name in ("arm", "hand")
    }

    fields = ["eef_pose", "fingertip_xyz", "hand_pointcloud"]
    if reader.calibration:
        fields.extend(("taxel_xyz", "taxel_tactile_force"))

    camera = reader.camera if "camera" in reader.datasets else None
    table_plane = None
    if camera:
        fields.extend(("rgb", "depth"))
        if camera.T_xarm_base_from_color is None:
            logger.warning("录制缺少相机外参，跳过场景点云")
        elif runtime.pointcloud.remove_table and reader.parameters.get("table_plane_abcd") is None:
            logger.warning("录制缺少桌面标定，跳过去桌面点云")
        else:
            fields.append("point_cloud")
            if runtime.pointcloud.remove_table:
                table_plane = reader.table_plane

    geometry = ObservationFeatures(ObservationSpec(fields, runtime))
    if camera:
        geometry.configure_camera(camera, table_plane)

    with _viewer(reader.path.name) as rr:
        _log_channels(rr, reader, ticks, states)
        _log_geometry(
            rr, reader, ticks, states, geometry,
            threshold=runtime.viewer.contact_threshold,
        )
        if camera:
            _log_camera_frames(rr, reader, ticks, geometry)

def show_zarr(
    path: Path,
    *,
    index: int,
    max_frames: int | None,
    threshold: float,
    info: bool,
) -> None:
    root = zarr.open_group(str(path), mode="r")
    episodes, episode_ends = read_episode_index(root)
    data = root["data"]
    require(0 <= index < len(episode_ends), f"--episode-index 应在 [0, {len(episode_ends)}) 内")
    first = int(episode_ends[index - 1]) if index else 0
    stop = int(episode_ends[index])
    if not info and max_frames is not None:
        stop = min(stop, first + max_frames)
    total = int(episode_ends[-1])
    reference_ns = read_tactile_clock(root, slice(first, stop), total=total)

    if info:
        print(path, len(episode_ends), "episodes", total, "frames", list(data))
        print(episodes[index]["name"], episodes[index]["episode_id"], stop - first, "frames")
        return

    if reference_ns is None or "taxel_xyz" not in data or "taxel_tactile_force" not in data:
        raise ValueError("请用 --preset tactile 导出触点坐标和分布力")
    processing = root.attrs["data_processing"]
    require(
        processing["taxel_xyz"]["clock"] == "tactile_dense_per_finger"
        and processing["taxel_tactile_force"]["unit"] == "sdk_count",
        "触点坐标与分布力的时间或单位不匹配",
    )
    print(episodes[index]["name"], episodes[index]["episode_id"])
    xyz, forces = data["taxel_xyz"], data["taxel_tactile_force"]
    shape = (total, *FIXED_OBSERVATION_SHAPES["taxel_tactile_force"])
    require(xyz.shape == forces.shape == shape, f"expected paired taxel arrays of shape {shape}")

    times_ns = reference_ns - reference_ns[0]
    with _viewer(f"{path.name} [{index}]") as rr:
        for batch, steps in _geometry_batches(stop - first, first):
            points, force = xyz[batch], forces[batch]
            valid = np.isfinite(points).all(axis=(1, 2, 3)) & np.isfinite(force).all(axis=(1, 2, 3))
            plot = _PlotBatch(rr, steps, times_ns[steps])
            plot.heatmap(force[..., 2])

            if not valid.all():
                points, force = points[valid], force[valid]
            plot.contacts(valid, points, force, threshold)

def _log_camera_frames(rr, reader, ticks, geometry):
    annotations = None
    if "cloud" not in reader.datasets and (reader.path / "hoi.h5").is_file():
        try:
            annotations = reader.read_hoi()
        except (RawDataError, OSError) as exc:
            logger.warning("跳过无效的可选物体标注，%s", exc)

    camera = reader.camera
    intrinsics = camera.color
    base_from_color = camera.T_xarm_base_from_color
    pinhole = rr.Pinhole(
        image_from_camera=intrinsics.matrix(),
        resolution=[intrinsics.width, intrinsics.height],
        image_plane_distance=1.25,
    )
    rr.log("camera/color", pinhole, static=True)

    if base_from_color is not None:
        axes = rr.Transform3D(
            translation=base_from_color[:3, 3],
            mat3x3=base_from_color[:3, :3],
            axis_length=0.15,
        )
        rr.log("camera/color", axes, static=True)

    # 每帧归到首次可见的控制拍，RGB 和深度各自保留主机首次接收时间。
    origin_ns = int(ticks["control_ns"][0])
    scale_m = camera.require_depth().scale_m
    samples = reader.stream("camera")
    first_step = ticks["camera_sequence"].searchsorted(samples["sequence"])
    needed = first_step < len(ticks)

    for frame_idx, frame in reader.iter_camera_frames(needed=needed):
        image = geometry.image(frame, keep_empty=True)
        rr.set_time_sequence("step", int(first_step[frame_idx]))

        rr.set_time_nanos("time", int(samples["rgb_timestamp_ns"][frame_idx]) - origin_ns)
        rr.log("camera/color/rgb", rr.Image(image["rgb"], color_model="RGB"))
        rr.set_time_nanos("time", int(samples["depth_timestamp_ns"][frame_idx]) - origin_ns)
        rr.log(
            "depth/image",
            rr.DepthImage(image["depth"], meter=1.0 / scale_m, depth_range=(0, 10000)),
        )

        rr.set_time_nanos("time", frame["timestamp_ns"] - origin_ns)
        if "point_cloud" in image:
            _log_points(rr, "pcd", image["point_cloud"])
        if annotations is not None:
            points = None
            if annotations.complete[frame_idx]:
                points = transform_task_points(
                    annotations.template, annotations.poses[frame_idx], base_from_color,
                )
            _log_points(rr, "object_pointcloud", points, colors=[255, 170, 0])

def _log_points(rr, path: str, points: np.ndarray | None, *, colors=None) -> None:
    if points is None or not len(points):
        rr.log(path, rr.Clear(recursive=False))
        return
    if points.shape[1] == XYZRGB_DIM:
        colors = (points[:, 3:] * 255.0).astype(np.uint8)
    rr.log(path, rr.Points3D(points[:, :3], colors=colors, radii=0.003))

def _time_columns(rr, steps, times_ns):
    return [rr.TimeSequenceColumn("step", steps), rr.TimeNanosColumn("time", times_ns)]

def _log_chart(rr, path, values, labels, indexes):
    for index, (label, column) in enumerate(zip(labels, values.T, strict=True)):
        entity = f"{path}/{index}"
        rr.log(entity, rr.SeriesLine(name=label), static=True)
        rr.send_columns(entity, indexes=indexes, columns=rr.Scalar.columns(scalar=column))

def _log_channels(rr, reader, ticks, states):
    """臂和手异步提交，目标曲线分别使用臂发布时间和手部 SDK 回执时间。"""
    origin_ns = int(ticks["control_ns"][0])
    steps = np.arange(len(ticks))
    action_steps = np.flatnonzero(reader.rejection[:len(ticks)] == b"")
    actions = reader.actions

    for device, state in states.items():
        names = [name.removeprefix("right_hand_") for name in JOINT_NAMES[device]]
        times_ns = np.subtract(state["timestamp_ns"], origin_ns, dtype=np.int64)
        _log_chart(rr, f"state/{device}_qpos", state["qpos"], names, _time_columns(rr, steps, times_ns))

        if action_steps.size:
            target_ns = actions["arm_published_ns"] if device == "arm" else actions["sdk_reply_ns"]
            targets = actions[f"{device}_target"][action_steps]
            indexes = _time_columns(rr, action_steps, target_ns[action_steps] - origin_ns)
            _log_chart(rr, f"action/action_{device}_joint_target", targets, names, indexes)

    # 完整回放时，停机反馈可能晚于末拍，沿用末拍序号但保留采样时间。
    samples = reader.stream("hand")
    preview = len(ticks) < reader.num_ticks
    if preview:
        stop = samples["sequence"].searchsorted(ticks["hand_sequence"][-1], "right")
        samples = samples[:stop]

    sample_steps = ticks["hand_sequence"].searchsorted(samples["sequence"])
    np.minimum(sample_steps, len(ticks) - 1, out=sample_steps)
    sample_ns = np.subtract(samples["timestamp_ns"], origin_ns, dtype=np.int64)
    _log_chart(
        rr, "state/hand_current_ma", samples["current_ma"], JOINT_NAMES["hand"],
        _time_columns(rr, sample_steps, sample_ns),
    )

    for event in reader.stream("overcurrent"):
        event_ns = int(event["timestamp_ns"])
        step = ticks["cutoff_ns"].searchsorted(event["available_ns"])
        if preview and step >= len(ticks):
            break
        rr.set_time_sequence("step", int(min(step, len(ticks) - 1)))
        rr.set_time_nanos("time", event_ns - origin_ns)
        joints = np.flatnonzero(event["joint_mask"]).tolist()
        rr.log(
            "overcurrent",
            rr.TextLog(f"{event['operation'].decode()} joints={joints or 'unknown'}", level="WARN"),
        )

    if reader.calibration:
        _log_tactile(rr, reader.calibration, samples, sample_steps, sample_ns)

def _log_tactile(rr, calibration, samples, sample_steps, sample_ns) -> None:
    start = samples["timestamp_ns"].searchsorted(calibration.valid_from_ns)
    hand = samples[start:]
    if not len(hand):
        return

    steps, times_ns = sample_steps[start:], sample_ns[start:]
    indexes = _time_columns(rr, steps, times_ns)
    hand_ns = hand["timestamp_ns"]

    # 未更新的指尖以 NaN 断开曲线，避免把缓存画成新测量。
    force = calibration.force("aggregate", hand["tactile_aggregate"])
    force[hand["tactile_aggregate_timestamp_ns"] != hand_ns[:, None]] = np.nan
    labels = [f"{name} (N)" for name in FINGERS]
    for axis, values in zip("xyz", np.moveaxis(force, -1, 0), strict=True):
        _log_chart(rr, f"state/hand_force_{axis}", values, labels, indexes)
    _log_chart(rr, "state/hand_contact_mag", np.linalg.norm(force, axis=-1), labels, indexes)

    # 只取 Z 轴，逐批处理 600 个触点，避免展开整轮三轴浮点副本。
    bias_z = calibration.bias_sdk["dense"][..., 2]
    peaks = np.empty((len(hand), len(FINGERS)), dtype=np.float32)
    for batch, _ in _geometry_batches(len(hand)):
        z = hand["tactile_dense"][batch, ..., 2] - bias_z
        z[hand["tactile_dense_timestamp_ns"][batch] != hand_ns[batch, None]] = np.nan
        peaks[batch] = z.max(axis=-1)
        _PlotBatch(rr, steps[batch], times_ns[batch]).heatmap(z)
    _log_chart(rr, "state/hand_peak_z", peaks, FINGERS, indexes)

def _geometry_batches(count, offset=0):
    for start in range(0, count, GEOMETRY_BATCH_SIZE):
        stop = min(start + GEOMETRY_BATCH_SIZE, count)
        yield slice(offset + start, offset + stop), np.arange(start, stop)

def _heatmap(z):
    # 拇指至小指横向排列。SDK 序号 i 对应列 i // 12、行 i % 12，远端朝上。
    grid = z.reshape(-1, 5, 10, 12).transpose(0, 3, 1, 2)[:, ::-1]
    valid = np.isfinite(grid)
    intensity = np.sqrt(np.clip(np.where(valid, grid, 0), 0, 255) / 255)
    images = np.full((*grid.shape[:3], 11, 3), 32, dtype=np.uint8)
    rgb = images[..., :10, :]
    rgb[..., 0] = np.minimum(2 * intensity, 1) * 255
    rgb[..., 1] = intensity**2 * 255
    rgb[..., 2] = 0
    rgb[~valid] = 102  # 无新读数的触点显示为 40% 灰。
    return images.reshape(len(z), 12, 55, 3)[:, :, :-1]

class _PlotBatch:
    """同一批数据共用控制拍号和相对时间，缺测的拍也保留在时间轴上。"""

    def __init__(self, rr, steps: np.ndarray, times_ns: np.ndarray):
        self.rr = rr
        self.steps = steps
        self.times_ns = times_ns

    def heatmap(self, z: np.ndarray) -> None:
        rr = self.rr
        images = _heatmap(z)
        image_format = rr.components.ImageFormat(
            images.shape[2], images.shape[1], color_model="RGB", channel_datatype="U8",
        )
        rr.send_columns(
            "tactile/z", indexes=_time_columns(rr, self.steps, self.times_ns),
            columns=rr.Image.columns(
                buffer=[frame.tobytes() for frame in images], format=[image_format] * len(images),
            ),
        )

    def contacts(self, valid, xyz, forces, threshold: float) -> None:
        colors = []
        if len(forces):
            xyz = xyz.reshape(len(forces), -1, 3)
            contact = np.linalg.norm(forces, axis=-1).reshape(xyz.shape[:2]) > threshold
            colors = CONTACT_COLORS[contact.astype(np.uint8)]
        self.points("taxels", valid, xyz, colors=colors, radius=0.0015)

    def points(self, path: str, valid, points, *, colors, radius=0.003) -> None:
        """时间轴覆盖整批，points 仅含有效拍，形状为 [有效拍数, 点数, 3]。"""
        rr = self.rr
        palette = np.asarray(colors, dtype=np.uint8)
        solid = palette.ndim == 1
        if palette.ndim < 3:
            palette = np.broadcast_to(palette, (np.count_nonzero(valid), *palette.shape))

        # 同一时间戳可能先清空再恢复，按连续区间发送才能保留先后顺序。
        breaks = np.flatnonzero(valid[1:] != valid[:-1]) + 1
        for start, stop in pairwise([0, *breaks, len(valid)]):
            frame_count = stop - start
            indexes = _time_columns(rr, self.steps[start:stop], self.times_ns[start:stop])
            if not valid[start]:
                rr.send_columns(
                    path, indexes=indexes,
                    columns=rr.Clear.columns(is_recursive=np.zeros(frame_count, dtype=bool)),
                )
                continue

            xyz, points = points[:frame_count], points[frame_count:]
            rgb, palette = palette[:frame_count].reshape(-1, 3), palette[frame_count:]
            per_point = rr.Points3D.columns(
                positions=xyz.reshape(-1, 3), colors=None if solid else rgb,
            ).partition(np.full(frame_count, xyz.shape[1]))
            per_frame = rr.Points3D.columns(colors=rgb if solid else None, radii=np.full(frame_count, radius))
            rr.send_columns(path, indexes=indexes, columns=[*per_point, *per_frame])

def _log_geometry(rr, reader, ticks, states, geometry, threshold):
    origin_ns = int(ticks["control_ns"][0])
    hoi_max_age_s = geometry.spec.runtime.execution.hoi_max_age_s
    if reader.calibration:
        taxel_spec = ObservationSpec(("taxel_xyz", "taxel_tactile_force"), geometry.spec.runtime)

    for batch, steps in _geometry_batches(len(ticks)):
        cutoff_ns = ticks["cutoff_ns"][batch]
        plot = _PlotBatch(rr, steps, cutoff_ns - origin_ns)

        arm_qpos = states["arm"]["qpos"][batch]
        arm_valid = np.isfinite(arm_qpos).all(axis=1)
        base_from_eef = geometry.arm_fk.forward_batch(arm_qpos[arm_valid])
        eef_xyz = base_from_eef[:, None, :3, 3]
        plot.points("eef", arm_valid, eef_xyz, colors=[255, 255, 255], radius=0.020)

        hand_qpos = states["hand"]["qpos"][batch]
        hand_valid = arm_valid & np.isfinite(hand_qpos).all(axis=1)

        # FK 只计算臂关节有效的行，手部掩码也要按相同行序筛选。
        eef_for_hand = base_from_eef[hand_valid[arm_valid]]
        values = geometry.hand_geometry(eef_for_hand, hand_qpos[hand_valid])
        plot.points("fingertips", hand_valid, values["fingertip_xyz"], colors=FINGERTIP_COLORS, radius=0.012)
        plot.points("hand_pointcloud", hand_valid, values["hand_pointcloud"], colors=[100, 180, 255])

        if reader.calibration:
            _log_taxels(
                plot, reader, ticks[batch],
                spec=taxel_spec,
                geometry=geometry,
                threshold=threshold,
            )

        if "cloud" in reader.datasets:
            # 同一帧可能过期或跨段，清空用本拍截止时间，可见点云保留来源时间。
            clouds = reader.latest("cloud", batch)
            visible = sample_is_fresh(clouds["timestamp_ns"], hoi_max_age_s, cutoff_ns)
            visible &= clouds["sequence_id"] >= ticks["camera_floor"][batch]
            cloud_times_ns = np.where(visible, clouds["timestamp_ns"], cutoff_ns) - origin_ns
            points = clouds["object_pointcloud"][visible]
            cloud_plot = _PlotBatch(rr, steps, cloud_times_ns)
            cloud_plot.points("object_pointcloud", visible, points, colors=[255, 170, 0])

def _log_taxels(plot: _PlotBatch, reader, ticks, spec, geometry, threshold: float) -> None:
    valid = np.zeros(len(ticks), dtype=bool)
    qpos_rows, hand_seq = [], []

    for row, tick in enumerate(ticks):
        try:
            aligned = align_observation(
                tick, spec, reader.read_range,
                hoi_sequence=None,
                calibration=reader.calibration,
            )
        except ObservationUnavailable:
            continue

        qpos = aligned.values["taxel_qpos"]
        if not np.isfinite(qpos).all():
            continue
        qpos_rows.append(qpos)
        hand_seq.append(aligned.hand_sample_sequence)
        valid[row] = True

    xyz = geometry.paired_taxel_xyz(np.stack(qpos_rows)) if qpos_rows else None
    samples = geometry.hand_samples(
        reader.stream("hand"), np.asarray(hand_seq, dtype=np.int64), reader.calibration,
    )
    forces = samples["taxel_tactile_force"]
    plot.contacts(valid, xyz, forces, threshold)

def main() -> None:
    parser = ConfigParser("离线查看 Raw 录制或 Zarr 触点，红色为 0 未接触，蓝色为 1 接触")
    parser.add_argument("episode", type=Path, help="Raw 单轮目录或含配对触点的 Zarr 目录")
    parser.add_argument("--episode-index", type=nonnegative_index, default=0, help="Zarr 中的轮次，从 0 开始")
    parser.add_argument("--info", action="store_true", help="打印摘要，不启动 Rerun")

    runtime, options = parser.options()
    path, index = options["episode"].expanduser(), options["episode_index"]
    if (path / ".zgroup").is_file():
        show_zarr(
            path,
            index=index,
            info=options["info"],
            max_frames=runtime.viewer.max_frames,
            threshold=runtime.viewer.contact_threshold,
        )
        return

    if index:
        parser.error("--episode-index 仅用于 Zarr")

    with RawEpisodeReader(path, tactile=() if options["info"] else None) as reader:
        if options["info"]:
            print_episode_info(reader)
        else:
            show_episode(reader, runtime)

if __name__ == "__main__":
    main()
