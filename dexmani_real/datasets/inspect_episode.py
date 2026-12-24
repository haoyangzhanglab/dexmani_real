"""从控制拍可见的样本复核动作、观测与来源时间。无需加载三维查看器。"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.datasets.raw.schema import JOINT_NAMES, RawDataError
from dexmani_real.observations.alignment import (
    HISTORY_SAMPLES,
    ObservationUnavailable,
    align_observation,
    interpolate_joint,
    visible_samples,
)
from dexmani_real.observations.spec import ObservationSpec
from dexmani_real.robots.xhand.feedback import tactile_validity

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig
    from dexmani_real.datasets.raw.reader import RawEpisodeReader

logger = logging.getLogger(__name__)


def print_episode_info(reader: RawEpisodeReader, *, hoi: bool) -> None:
    """快速查看数据来源、可用段和标注覆盖，不解码视频。"""
    source = reader.source_metadata()
    print(f"{reader.path}  ·  {reader.task_label}  ·  {source['collection_source']}")
    rgb = ("已保存" if reader.rgb_path.is_file() else "缺失") if reader.camera_enabled else "未启用"
    print(f"{reader.num_ticks} 行，{reader.control_hz:g} Hz，RGB {rgb}")
    print(f"文件结束原因 {reader.termination_reason}，最终结果 {source['final_termination_reason']}")
    if source["termination_details"] or source["error_stages"]:
        print(f"停止详情 {source['termination_details']}，错误阶段 {source['error_stages']}")
    print("原生样本", {name: len(ds) for name, ds in reader.datasets.items()})
    if reader.hand_enabled:
        affected, uncertain = reader.warning_audit
        count = len(reader.stream("overcurrent"))
        print("过流事件", count, "相关位置动作", int(affected.sum()), "未明确归属", uncertain)
        print("末次手部保持", source["hand_hold"])

    attempts = Counter(reader.commands["kind"].astype(str).tolist())
    print("提交记录", dict(attempts), "臂首次伺服成功", int(reader.commands["servo_ok"].sum()))
    print("未通过回放检查", dict(Counter(reader.rejection[~reader.replayable].tolist())))
    print("控制事件", dict(Counter(reader.events["name"].astype(str).tolist())))
    if reason := source["recording_truncated_reason"]:
        print(f"截断原因 {reason}")
    if source["has_submission_failure_report"]:
        print("存在提交故障记录，请核对 episode.json")
    for index, (start, stop) in enumerate(reader.replay_ranges):
        owner = reader.actions["source"][start].decode()
        print(f"回放候选段 {index}  [{start}, {stop})  {owner}")
    if not hoi:
        return
    anchors, annotations = reader.tracking
    if anchors is not None and annotations is None:
        print(f"HOI  实时点云，引用 {len(np.unique(anchors))} 个相机帧")
    elif annotations is not None:
        names = ", ".join(annotations.template["object_names"])
        print(f"HOI  {names}，完整场景 {annotations.complete.sum()}/{len(annotations.complete)}")


def aligned_observations(
    reader: RawEpisodeReader, runtime: RealConfig, ticks: np.ndarray, *, point_cloud: bool, anchors: np.ndarray | None
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """策略沿用实际输入。示教按导出规则重建，有物体跟踪时绑定其来源帧。"""
    reference = ticks["reference_ns"].copy()
    images = ticks["image_sequence"].copy()
    latest = ticks["camera_sequence"]
    first = reader.stream("camera")["sequence"][0]
    visible_images = (images >= np.maximum(first, latest - HISTORY_SAMPLES + 1)) & (images <= latest)
    valid_time = (reference > 0) & (reference <= ticks["cutoff_ns"])
    if ((images != 0) & ~(visible_images & valid_time)).any():
        raise RawDataError("recorded image outside the visible camera history or invalid reference time")
    if not reader.hand_enabled:
        return {}, reference, images

    # 跨实验查阅时，默认频率可能放宽或收紧录制时的插值和配图范围。
    arm_hz, fps = reader.arm_feedback_hz, reader.camera_fps
    if arm_hz != runtime.arm.feedback_hz or fps != runtime.camera.fps:
        logger.warning("采样频率与当前配置不同，预览按录制时的机械臂 %g Hz、相机 %d FPS 对齐", arm_hz, fps)
        runtime = replace(
            runtime, arm=replace(runtime.arm, feedback_hz=arm_hz), camera=replace(runtime.camera, fps=fps)
        )

    visual = "object_pointcloud" if anchors is not None else "point_cloud" if point_cloud else "rgb"
    spec = ObservationSpec(("joint_state", visual))
    streams = {name: reader.stream(name) for name in spec.streams}
    joints = {name: np.full((len(ticks), len(names)), np.nan) for name, names in JOINT_NAMES.items()}
    for i, tick in enumerate(ticks):
        if reference[i]:
            visible = visible_samples(tick, streams, joints)
            for name, rows in visible.items():
                try:
                    joints[name][i], _ = interpolate_joint(rows, int(reference[i]), name, runtime)
                except ObservationUnavailable:
                    continue  # 策略可能只用了其中一路，不能为另一路外推。
        elif tick["phase"] not in (b"RUNNING", b"RESUMING", b"RETURNING", b"RETURN_PENDING"):
            try:
                anchor = int(anchors[i]) if anchors is not None else None
                row = align_observation(tick, streams, spec, runtime, hoi_sequence=anchor)
            except ObservationUnavailable:
                continue
            reference[i], images[i] = row.reference_ns, row.image_sequence
            for name, values in joints.items():
                values[i] = row.values[f"{name}_qpos"]
    return joints, reference, images


def tactile_magnitudes(
    reader: RawEpisodeReader, runtime: RealConfig, ticks: np.ndarray, reference: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """逐指展示可见触觉，没有参考或超出同一历史窗口时留空。"""
    rows = reader.stream("hand")
    latest = ticks["hand_sequence"] - rows["sequence"][0]
    idx = latest
    if reference is not None:
        idx = np.minimum(latest, rows["timestamp_ns"].searchsorted(reference, side="right") - 1)
    selected = idx.clip(min=0)
    stamps = rows["tactile_aggregate_timestamp_ns"][selected]
    valid = tactile_validity(stamps, now_ns=ticks["cutoff_ns"][:, None], max_age_s=runtime.hand.tactile_max_age_s)
    if reference is not None:
        visible = (idx >= 0) & (latest - idx < HISTORY_SAMPLES)
        valid &= visible[:, None] & (stamps <= reference[:, None])
    # 反馈帧会沿用部分手指上次有效的读数。有效点各用自己的采样时间，
    # 缺失时只在查看时刻画一个空值，避免曲线跨过失效区间。
    gaps = rows["timestamp_ns"][latest] if reference is None else np.where(reference, reference, ticks["cutoff_ns"])
    times = np.where(valid, stamps.astype(np.int64), gaps.astype(np.int64)[:, None])
    magnitude = np.hypot.reduce(rows["tactile_aggregate"][selected], axis=2, dtype=np.float64)
    magnitude[~valid] = np.nan
    return magnitude, times
