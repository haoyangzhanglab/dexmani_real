"""按 Raw 相机来源跟踪，并在同一连续段内保持或修补短缺口。"""

from collections.abc import Iterator

import numpy as np

from dexmani_real.utils.timing import sample_is_fresh

GAP_WINDOW_NS = 1_000_000_000


def _held_sources(timing, segment_starts, anchors, missing, max_age_s) -> Iterator[tuple[int, int]]:
    """仅缺失行沿用同段直接观测到的完整场景，返回控制行到原始行的映射。"""
    source = None
    for row in range(len(timing)):
        if row in segment_starts:
            source = None
        if anchors[row]:
            source = row
        elif missing[row] and source is not None and sample_is_fresh(
            timing["camera_ns"][source], max_age_s, timing["observation_ns"][row]
        ):
            yield row, source


def repair_gap(tracker, name, obj, gap, before, after, times, poses, valid, quality):
    """在独立相机帧上从两端回补。遇到过期帧、已补帧或失败候选就停止。"""
    repaired = []
    for anchor, path in ((after, range(after - 1, before, -1)), (before, range(before + 1, after))):
        seed, seed_ns = poses[anchor, obj], int(times[anchor])
        for index in path:
            frame = gap[index - before - 1]
            if frame is None or valid[index, obj]:
                break
            result = tracker.refine_from_pose(name, frame, seed, seed_ns)
            if result is None:
                break
            candidate, metrics = result
            # 深度可能无法区分朝向，接回相邻有效帧时拒绝超过 90° 的翻转。
            turns = (
                np.trace(poses[neighbor, obj, :3, :3].T @ candidate[:3, :3])
                for neighbor in (index - 1, index + 1) if valid[neighbor, obj]
            )
            if any(turn < 1 for turn in turns):
                break
            poses[index, obj] = candidate
            valid[index, obj] = True
            quality[index][obj] = metrics
            repaired.append(int(frame.source_sequence))
            seed, seed_ns = candidate, int(times[index])
    return repaired


def annotate_episode(frames, tracker, prompts, timing, segment_starts, *, hoi_max_age_s, repair_gaps):
    """提示词按模板排序，帧按控制行排列，重复来源为 None。"""
    sequence = timing["camera_sequence"]
    fresh = timing["observation_ns"] - timing["camera_ns"] < int(hoi_max_age_s * 1e9)
    first = np.r_[True, sequence[1:] != sequence[:-1]]
    source = np.cumsum(first) - 1
    times = timing["camera_ns"][first]
    names = list(prompts)
    poses = np.full((len(times), len(names), 4, 4), np.nan, np.float32)
    direct = np.zeros(poses.shape[:2], bool)
    valid = np.zeros_like(direct)
    quality = []
    repaired: dict[str, list[int]] = {}
    segment_starts = set(segment_starts)

    for row, frame in enumerate(frames):
        if repair_gaps and row in segment_starts:
            # Raw 以第 0 行开段。即使段首复用上一段的相机帧，也先清空锚点。
            anchors = [-1] * len(names)
            gaps: list[list] = [[] for _ in names]
        if frame is None:
            continue
        index = int(source[row])
        scene = tracker.initialize(frame, prompts) if index == 0 else tracker.track(frame)
        quality.append([scene.quality[name] for name in names])
        for obj, name in enumerate(names):
            if name in scene.poses:
                poses[index, obj] = scene.poses[name]
                direct[index, obj] = True
                valid[index, obj] = fresh[row]
            if not repair_gaps:
                continue
            # 仅缓存同段、同物体距上个实测锚点一秒以内的缺帧。各物体共享帧引用。
            before, gap = anchors[obj], gaps[obj]
            if before >= 0 and times[index] - times[before] > GAP_WINDOW_NS:
                gap.clear()
                anchors[obj] = before = -1
            if not valid[index, obj]:
                if before >= 0:
                    gap.append(frame if fresh[row] else None)
                continue
            if gap:
                fixed = repair_gap(tracker, name, obj, gap, before, index, times, poses, valid, quality)
                if fixed:
                    repaired.setdefault(name, []).extend(fixed)
                gap.clear()
            anchors[obj] = index

    # 先选择每行实际使用的来源，再展开位姿。回补与段首重复帧都不能成为保持锚点。
    observed = direct.all(axis=1)[source]
    accepted = dict(zip(names, direct[source].sum(axis=0).tolist(), strict=True))
    print(f"直接接受 {observed.sum()}/{len(timing)} 行完整场景，逐物体 {accepted}")
    complete = first & observed & fresh
    missing = fresh & ~valid.all(axis=1)[source]
    held_rows = {}
    for row, anchor in _held_sources(timing, segment_starts, complete, missing, hoi_max_age_s):
        source[row] = source[anchor]
        held_rows[row] = int(sequence[anchor])
    valid = valid[source] & fresh[:, None]
    no_quality: tuple[dict, ...] = tuple({} for _ in names)
    row_quality = [
        tuple(quality[index]) if fresh[row] and row not in held_rows else no_quality
        for row, index in enumerate(source)
    ]
    provenance: dict = {"short_hold": {"max_age_s": hoi_max_age_s, "held_rows": held_rows}}
    if repair_gaps:
        if held_rows and repaired:
            # 同一序列的重复行可能只在部分行被整场景保持覆盖。
            retained = set(sequence[first][source[fresh]])
            repaired = {
                name: kept for name, seqs in repaired.items()
                if (kept := [seq for seq in seqs if seq in retained])
            }
        provenance["offline_backtrack"] = repaired
        print(f"补回 {sum(map(len, repaired.values()))} 个物体位姿")
    if held_rows:
        print(f"短时保持 {len(held_rows)} 行物体点云")
    return poses[source], row_quality, valid, provenance
