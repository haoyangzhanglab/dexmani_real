"""按 Raw 相机来源跟踪，并在同一连续段内保持或修补短缺口。"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.geometry.camera import DepthProjector
from dexmani_real.perception.alignment import rgbd_in_sync
from dexmani_real.perception.hoi import HOITrackingTask, tracking_frame
from dexmani_real.storage.hdf5_reader import RawReader
from dexmani_real.storage.hoi_annotations import write_hoi
from dexmani_real.storage.schema import RawDataError
from dexmani_real.utils.validation import positive_number

GAP_WINDOW_NS = 1_000_000_000


def _repair_gap(tracker, name, gap, times, poses, valid):
    """单物体的时间和标注切片包含两端锚点，gap 只保存中间帧。先回溯，再从左端补齐。"""
    repaired = []
    last = len(gap) + 1
    for anchor, path in ((last, range(last - 1, 0, -1)), (0, range(1, last))):
        seed, seed_ns = poses[anchor], int(times[anchor])
        for i in path:
            frame = gap[i - 1]
            if frame is None or valid[i]:
                break
            result = tracker.refine_from_pose(name, frame, seed, seed_ns)
            if result is None:
                break
            candidate, _ = result
            # 深度可能无法区分朝向，接回相邻有效帧时拒绝超过 90° 的翻转。
            turns = (np.trace(poses[j, :3, :3].T @ candidate[:3, :3]) for j in (i - 1, i + 1) if valid[j])
            if any(turn < 1 for turn in turns):
                break
            poses[i], valid[i] = candidate, True
            repaired.append(int(frame.source_sequence))
            seed, seed_ns = candidate, int(times[i])
    return repaired


def _track_sources(frames, tracker, prompts, times, starts, fresh, repair_gaps):
    """相机来源只跟踪一次。仅为有直接观测的物体保留一秒内的缺帧，各物体共享帧引用。"""
    poses = np.full((len(times), len(prompts), 4, 4), np.nan, np.float32)
    direct = np.zeros(len(times), bool)
    valid = np.zeros(poses.shape[:2], bool)
    pending: dict[str, tuple[int, list]] = {}
    repaired: dict[str, list[int]] = {}
    initialized = False
    for index, (frame, new_segment, is_fresh) in enumerate(zip(frames, starts, fresh, strict=True)):
        if new_segment or frame is None:
            pending.clear()
        if frame is None:
            continue
        scene = tracker.track(frame) if initialized else tracker.initialize(frame, prompts)
        initialized = True
        for obj, name in enumerate(prompts):
            if name in scene.poses:
                poses[index, obj] = scene.poses[name]
                valid[index, obj] = is_fresh
            if not repair_gaps:
                continue
            if name in pending:
                before, gap = pending[name]
                if times[index] - times[before] > GAP_WINDOW_NS:
                    del pending[name]
                elif not valid[index, obj]:
                    gap.append(frame if is_fresh else None)
                elif gap:
                    span = slice(before, index + 1)
                    fixed = _repair_gap(tracker, name, gap, times[span], poses[span, obj], valid[span, obj])
                    if fixed:
                        repaired.setdefault(name, []).extend(fixed)
            if valid[index, obj]:
                pending[name] = (index, [])
        # 后续回补会更新过去的 valid，不能让回补帧成为保持锚点。
        direct[index] = valid[index].all()
    return poses, direct, valid, repaired


def annotate_episode(frames, tracker, prompts, timing, segment_starts, *, hoi_max_age_s, repair_gaps):
    """整轮连续跟踪。短时保持和离线修补只引用同一段的锚点。"""
    sequence = timing["sequence"]
    # Raw 来源时钟为 uint64，与有符号发布时间做差前统一为整数纳秒。
    stamps = timing["timestamp_ns"].astype(np.int64, copy=False)
    max_age_ns = int(hoi_max_age_s * 1e9)
    fresh = timing["available_ns"] - stamps < max_age_ns
    indices = np.arange(len(timing))
    starts = np.zeros(len(timing), dtype=bool)
    starts[list(segment_starts)] = True
    poses, direct, valid, repaired = _track_sources(frames, tracker, prompts, stamps, starts, fresh, repair_gaps)

    missing = fresh & ~valid.all(axis=1)
    # 段首无条件覆盖旧锚点。新段没有直接观测到完整场景时，direct[anchor] 为假。
    anchor = np.maximum.accumulate(np.where(starts | direct, indices, 0))
    age_ns = timing["available_ns"] - stamps[anchor]
    held = missing & direct[anchor] & (age_ns < max_age_ns)
    source = np.where(held, anchor, indices)
    held_rows = dict(zip(np.flatnonzero(held).tolist(), sequence[source[held]].tolist(), strict=True))
    provenance: dict = {"short_hold": {"max_age_s": hoi_max_age_s, "held_rows": held_rows}}
    if repair_gaps:
        if held_rows and repaired:
            replaced = set(sequence[held])
            repaired = {
                name: kept for name, seqs in repaired.items() if (kept := [seq for seq in seqs if seq not in replaced])
            }
        provenance["offline_backtrack"] = repaired
    return poses[source], valid[source], provenance


def annotate_episodes(
    episodes: Iterable[str | Path],
    task: str | Path,
    *,
    tracking_config=None,
    overwrite: bool = False,
    repair_gaps: bool = False,
    hoi_max_age_s: float = ExecutionConfig().hoi_max_age_s,
) -> None:
    hoi_max_age_s = positive_number("hoi_max_age_s", hoi_max_age_s)
    tracking = HOITrackingTask(task, tracking_config)
    expected = tracking.settings(hoi_max_age_s, repair_gaps=repair_gaps)
    tracker = None

    for episode in episodes:
        with RawReader(episode) as reader:
            output = reader.path / "hoi.h5"
            timing = reader.stream("camera")
            if output.exists() and not overwrite:
                saved = reader.read_hoi(expected_template=tracking.template).tracking
                changes = [key for key, value in expected.items() if saved[key] != value]
                if changes:
                    raise RawDataError(f"{output}: HOI 设置不一致 {', '.join(changes)}，确认重算后使用 --overwrite")
                print(f"跳过已有 HOI：{reader.path}")
                continue
            segment_starts = reader.camera_segment_starts
            camera = reader.calibrated_camera
            projector = DepthProjector(camera)
            synced = rgbd_in_sync(timing, round(1e9 / reader.parameter("camera_config", "fps")))
            rows = reader.iter_camera_frames(needed=synced)
            if tracker is None:
                tracking.check_resources()
                tracker = tracking.create_tracker()
            print(f"标注 {reader.path}")
            frames = (
                tracking_frame(projector, row, source_sequence=row["sequence_id"]) if row else None for row in rows
            )
            poses, valid, provenance = annotate_episode(
                frames,
                tracker,
                tracking.prompts,
                timing,
                segment_starts,
                hoi_max_age_s=hoi_max_age_s,
                repair_gaps=repair_gaps,
            )

        write_hoi(
            output,
            tracking.template,
            poses,
            camera,
            timing=timing,
            segment_starts=segment_starts,
            object_valid=valid,
            tracking_config=expected["tracking_config"] | provenance,
            overwrite=overwrite,
        )
        print(f"{output} 已写入 {len(poses)} 帧，完整场景 {valid.all(axis=1).sum()} 帧")
