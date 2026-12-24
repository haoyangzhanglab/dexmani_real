import numpy as np


def annotate_episode(frames, tracker, prompts, timing, segment_starts, *, hoi_max_age_s, repair_window_s=None):
    sequence = timing["sequence"]
    # Raw 来源时钟为 uint64，与有符号发布时间做差前统一为整数纳秒。
    stamps, max_age_ns = timing["timestamp_ns"].astype(np.int64, copy=False), int(hoi_max_age_s * 1e9)
    fresh = timing["available_ns"] - stamps < max_age_ns
    indices = np.arange(len(timing))
    starts = np.zeros(len(timing), dtype=bool)
    starts[list(segment_starts)] = True
    repair_window_ns = int(repair_window_s * 1e9) if repair_window_s is not None else None
    poses, direct, valid = _track_sources(frames, tracker, prompts, stamps, starts, fresh, repair_window_ns)

    missing = fresh & ~valid.all(axis=1)
    # 回补帧不能成为保持锚点，段首也不能继承上一段的场景。
    observed = direct.all(axis=1)
    anchor = np.maximum.accumulate(np.where(starts | observed, indices, 0))
    age_ns = timing["available_ns"] - stamps[anchor]
    held = missing & observed[anchor] & (age_ns < max_age_ns)
    source = np.where(held, anchor, indices)
    held_rows = dict(zip(np.flatnonzero(held).tolist(), sequence[source[held]].tolist(), strict=True))
    provenance: dict = {"short_hold": {"max_age_s": hoi_max_age_s, "held_rows": held_rows}}
    if repair_window_s is not None:
        repaired = valid & ~direct & ~held[:, None]
        provenance["offline_backtrack"] = {
            name: sequence[mask].tolist() for name, mask in zip(prompts, repaired.T, strict=True) if mask.any()
        }
    return poses[source], valid[source], provenance


def _track_sources(frames, tracker, prompts, times, starts, fresh, repair_window_ns):
    poses = np.full((len(times), len(prompts), 4, 4), np.nan, np.float32)
    valid = np.zeros(poses.shape[:2], bool)
    direct = np.zeros_like(valid)
    pending: dict[str, tuple[int, list]] = {}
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
            if repair_window_ns is None:
                continue
            if name in pending:
                before, gap = pending[name]
                if times[index] - times[before] > repair_window_ns:
                    del pending[name]
                elif not valid[index, obj]:
                    gap.append(frame if is_fresh else None)
                elif gap:
                    span = slice(before, index + 1)
                    _repair_gap(tracker, name, gap, times[span], poses[span, obj], valid[span, obj])
            if valid[index, obj]:
                pending[name] = (index, [])
        direct[index] = valid[index]
    return poses, direct, valid


def _repair_gap(tracker, name, gap, times, poses, valid):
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
            seed, seed_ns = candidate, int(times[i])
