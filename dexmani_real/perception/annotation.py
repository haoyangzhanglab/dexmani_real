"""按 Raw 相机来源跟踪，并在同一连续段内保持或修补短缺口。"""

import numpy as np

GAP_WINDOW_NS = 1_000_000_000


def _repair_gap(tracker, name, gap, times, poses, valid, quality):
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
            candidate, metrics = result
            # 深度可能无法区分朝向，接回相邻有效帧时拒绝超过 90° 的翻转。
            turns = (np.trace(poses[j, :3, :3].T @ candidate[:3, :3]) for j in (i - 1, i + 1) if valid[j])
            if any(turn < 1 for turn in turns):
                break
            poses[i], quality[i], valid[i] = candidate, metrics, True
            repaired.append(int(frame.source_sequence))
            seed, seed_ns = candidate, int(times[i])
    return repaired


def _track_sources(frames, tracker, prompts, times, starts, fresh, repair_gaps):
    """相机来源只跟踪一次。仅为有直接观测的物体保留一秒内的缺帧，各物体共享帧引用。"""
    poses = np.full((len(times), len(prompts), 4, 4), np.nan, np.float32)
    direct = np.zeros(poses.shape[:2], bool)
    valid = np.zeros_like(direct)
    quality = np.empty(direct.shape, object)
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
            quality[index, obj] = scene.quality[name]
            if name in scene.poses:
                poses[index, obj] = scene.poses[name]
                direct[index, obj] = True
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
                    fixed = _repair_gap(
                        tracker, name, gap, times[span], poses[span, obj], valid[span, obj], quality[span, obj]
                    )
                    if fixed:
                        repaired.setdefault(name, []).extend(fixed)
            if valid[index, obj]:
                pending[name] = (index, [])
    return poses, quality, direct, valid, repaired


def annotate_episode(frames, tracker, prompts, timing, segment_starts, *, hoi_max_age_s, repair_gaps):
    """提示词按模板排序，帧按控制行排列，重复来源为 None。"""
    sequence = timing["camera_sequence"]
    max_age_ns = int(hoi_max_age_s * 1e9)
    fresh = timing["observation_ns"] - timing["camera_ns"] < max_age_ns
    first = np.r_[True, sequence[1:] != sequence[:-1]]
    source = np.cumsum(first) - 1
    starts = np.zeros(len(timing), dtype=bool)
    starts[list(segment_starts)] = True
    poses, quality, direct, valid, repaired = _track_sources(
        frames, tracker, prompts, timing["camera_ns"][first], starts, fresh, repair_gaps
    )

    # 先选择每行实际使用的来源，再展开位姿。回补与段首重复帧都不能成为保持锚点。
    observed = direct.all(axis=1)[source]
    accepted = dict(zip(prompts, direct[source].sum(axis=0).tolist(), strict=True))
    print(f"直接接受 {observed.sum()}/{len(timing)} 行完整场景，逐物体 {accepted}")
    complete = first & observed & fresh
    missing = fresh & ~valid.all(axis=1)[source]
    # 段首无条件覆盖旧锚点。新段没有直接观测到完整场景时，complete[anchor] 为假。
    anchor = np.maximum.accumulate(np.where(starts | complete, np.arange(len(timing)), 0))
    age_ns = timing["observation_ns"] - timing["camera_ns"][anchor]
    held = missing & complete[anchor] & (age_ns < max_age_ns)
    source[held] = source[anchor[held]]
    held_rows = dict(zip(np.flatnonzero(held).tolist(), sequence[anchor[held]].tolist(), strict=True))
    valid = valid[source] & fresh[:, None]
    no_quality: tuple[dict, ...] = tuple({} for _ in prompts)
    row_quality = [
        tuple(quality[index]) if fresh[row] and not held[row] else no_quality for row, index in enumerate(source)
    ]
    provenance: dict = {"short_hold": {"max_age_s": hoi_max_age_s, "held_rows": held_rows}}
    if repair_gaps:
        if held_rows and repaired:
            # 同一序列的重复行可能只在部分行被整场景保持覆盖。
            retained = set(sequence[first][source[fresh]])
            repaired = {
                name: kept for name, seqs in repaired.items() if (kept := [seq for seq in seqs if seq in retained])
            }
        provenance["offline_backtrack"] = repaired
        print(f"补回 {sum(map(len, repaired.values()))} 个物体位姿")
    if held_rows:
        print(f"短时保持 {len(held_rows)} 行物体点云")
    return poses[source], row_quality, valid, provenance
