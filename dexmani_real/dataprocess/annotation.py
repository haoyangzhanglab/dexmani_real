"""按 Raw 相机来源跟踪，并在同一连续段内保持或修补短缺口。"""

from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.validation import positive_seconds
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.perception.hoi import load_task_template, load_tracking_inputs
from dexmani_real.storage.hdf5_reader import RawReader
from dexmani_real.storage.hoi_annotations import write_hoi
from dexmani_real.storage.schema import RawDataError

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
    observed = np.ones(len(times), bool)
    valid = np.zeros(poses.shape[:2], bool)
    pending: dict[str, tuple[int, list]] = {}
    repaired: dict[str, list[int]] = {}
    index = -1
    for frame, new_segment, is_fresh in zip(frames, starts, fresh, strict=True):
        if new_segment:
            pending.clear()  # 段首复用上一段的相机帧时也要清空锚点。
        if frame is None:
            continue
        index += 1
        scene = tracker.initialize(frame, prompts) if index == 0 else tracker.track(frame)
        for obj, name in enumerate(prompts):
            if name in scene.poses:
                poses[index, obj] = scene.poses[name]
                valid[index, obj] = is_fresh
            else:
                observed[index] = False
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
    return poses, observed, valid, repaired


def annotate_episode(frames, tracker, prompts, timing, segment_starts, *, hoi_max_age_s, repair_gaps):
    """提示词按模板排序，帧按控制行排列，重复来源为 None。"""
    sequence = timing["camera_sequence"]
    max_age_ns = int(hoi_max_age_s * 1e9)
    fresh = timing["observation_ns"] - timing["camera_ns"] < max_age_ns
    first = np.r_[True, sequence[1:] != sequence[:-1]]
    source = np.cumsum(first) - 1
    starts = np.zeros(len(timing), dtype=bool)
    starts[list(segment_starts)] = True
    poses, observed, valid, repaired = _track_sources(
        frames, tracker, prompts, timing["camera_ns"][first], starts, fresh, repair_gaps
    )

    # 先选择每行实际使用的来源，再展开位姿。回补与段首重复帧都不能成为保持锚点。
    complete = first & observed[source] & fresh
    missing = fresh & ~valid.all(axis=1)[source]
    # 段首无条件覆盖旧锚点。新段没有直接观测到完整场景时，complete[anchor] 为假。
    anchor = np.maximum.accumulate(np.where(starts | complete, np.arange(len(timing)), 0))
    age_ns = timing["observation_ns"] - timing["camera_ns"][anchor]
    held = missing & complete[anchor] & (age_ns < max_age_ns)
    source[held] = source[anchor[held]]
    held_rows = dict(zip(np.flatnonzero(held).tolist(), sequence[anchor[held]].tolist(), strict=True))
    valid = valid[source] & fresh[:, None]
    provenance: dict = {"short_hold": {"max_age_s": hoi_max_age_s, "held_rows": held_rows}}
    if repair_gaps:
        if held_rows and repaired:
            # 同一序列的重复行可能只在部分行被整场景保持覆盖。
            retained = set(sequence[first][source[fresh]])
            repaired = {
                name: kept for name, seqs in repaired.items() if (kept := [seq for seq in seqs if seq in retained])
            }
        provenance["offline_backtrack"] = repaired
    return poses[source], valid, provenance


def annotate_episodes(
    episodes: Iterable[str | Path],
    task: str | Path,
    *,
    tracking_config=None,
    overwrite: bool = False,
    repair_gaps: bool = False,
    hoi_max_age_s: float = ExecutionConfig().hoi_max_age_s,
) -> None:
    positive_seconds("hoi_max_age_s", hoi_max_age_s)
    from cordvip_geometry import RGBDFrame, SceneTracker, TrackingConfig

    task = Path(task).expanduser().resolve()
    template = load_task_template(task)
    config = tracking_config or TrackingConfig()
    settings = asdict(config)
    expected = {"tracking_config": settings, "hold_max_age_s": hoi_max_age_s, "repair_gaps": repair_gaps}
    tracker = None

    for episode in episodes:
        with RawReader(episode) as reader:
            output = reader.path / "hoi.h5"
            timing = reader.read_timing(source_clocks=("camera_ns",))
            if output.exists() and not overwrite:
                saved = reader.read_hoi(timing, expected_template=template).tracking
                changes = [key for key, value in expected.items() if saved[key] != value]
                if changes:
                    raise RawDataError(f"{output}: HOI 设置不一致 {', '.join(changes)}，确认重算后使用 --overwrite")
                print(f"跳过已有 HOI：{reader.path}")
                continue
            segment_starts = reader.segment_starts
            camera = reader.calibrated_camera
            rows = reader.iter_camera_frames(timing)
            if tracker is None:
                mesh_paths, prompts = load_tracking_inputs(task, template["object_names"].tolist())
                from cordvip_geometry.tracking import check_tracking_resources

                check_tracking_resources(PROJECT_DIR, config, prompts)
                tracker = SceneTracker(mesh_paths, workspace=PROJECT_DIR, config=config)
            print(f"标注 {reader.path}")
            frames = (
                None if row is None else RGBDFrame.from_camera(camera, row, source_sequence=row["sequence_id"])
                for row in rows
            )
            poses, valid, provenance = annotate_episode(
                frames, tracker, prompts, timing, segment_starts, hoi_max_age_s=hoi_max_age_s, repair_gaps=repair_gaps
            )

        write_hoi(
            output,
            template,
            poses,
            camera,
            timing=timing,
            segment_starts=segment_starts,
            object_valid=valid,
            tracking_config=settings | provenance,
            overwrite=overwrite,
        )
        print(f"{output} 已写入 {len(poses)} 帧，完整场景 {valid.all(axis=1).sum()} 帧")
