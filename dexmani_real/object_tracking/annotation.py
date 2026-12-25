import numpy as np

def annotate_episode(frames, tracker, task, timing, segment_starts):
    sequence = timing["sequence"]
    # Raw 来源时钟为 uint64，与有符号发布时间做差前统一为整数纳秒。
    stamps, max_age_ns = timing["timestamp_ns"].astype(np.int64, copy=False), int(task.hold_max_age_s * 1e9)
    fresh = timing["available_ns"] - stamps < max_age_ns
    indices, starts = np.arange(len(timing)), np.zeros(len(timing), dtype=bool)
    starts[segment_starts] = True
    repair_window_ns = int(task.repair_window_s * 1e9) if task.repair_window_s is not None else None
    poses, direct, valid = _track_sources(frames, tracker, task.prompts, stamps, starts, fresh, repair_window_ns)
    missing, observed = fresh & ~valid.all(axis=1), direct.all(axis=1)  # 回补帧不能成为保持锚点，段首也不能继承上一段的场景。
    anchor = np.maximum.accumulate(np.where(starts | observed, indices, 0))
    held = missing & observed[anchor] & ((timing["available_ns"] - stamps[anchor]) < max_age_ns)
    source = np.where(held, anchor, indices)
    held_rows = dict(zip(np.flatnonzero(held).tolist(), sequence[source[held]].tolist(), strict=True))
    provenance: dict = {"short_hold": {"max_age_s": task.hold_max_age_s, "held_rows": held_rows}}
    if repair_window_ns is not None:
        repaired = valid & ~direct & ~held[:, None]
        provenance["offline_backtrack"] = {
            name: sequence[mask].tolist() for name, mask in zip(task.prompts, repaired.T, strict=True) if mask.any()
        }
    return poses[source], valid[source], provenance

def _track_sources(frames, tracker, prompts, times, starts, fresh, repair_window_ns):
    poses = np.full((len(times), len(prompts), 4, 4), np.nan, np.float32)
    direct = np.zeros(poses.shape[:2], bool)
    valid = direct if repair_window_ns is None else np.zeros_like(direct)
    pending: dict[str, tuple[int, list]] = {}
    scene = None
    for index, (frame, new_segment, is_fresh) in enumerate(zip(frames, starts, fresh, strict=True)):
        if new_segment or frame is None:
            pending.clear()
        if frame is None:
            continue
        scene = tracker.initialize(frame, prompts) if scene is None else tracker.track(frame)
        for obj, name in enumerate(prompts):
            if name in scene.poses:
                poses[index, obj], direct[index, obj] = scene.poses[name], is_fresh
            if repair_window_ns is None:
                continue
            # 仅直接观测开启新的回补窗口。过期、跨段和断流都丢弃未闭合的缺口。
            before, gap = pending.pop(name, (index, None))
            in_window = times[index] - times[before] <= repair_window_ns
            if direct[index, obj]:
                valid[index, obj] = True
                if gap and in_window:
                    span = slice(before, index + 1)
                    _repair_gap(tracker, name, gap, times[span], poses[span, obj], valid[span, obj])
                pending[name] = index, []
            elif gap is not None and in_window:
                gap.append(frame if is_fresh else None)
                pending[name] = before, gap
    return poses, direct, valid

def _repair_gap(tracker, name, gap, times, poses, valid):
    last = len(gap) + 1
    for anchor, path in ((last, range(last - 1, 0, -1)), (0, range(1, last))):
        seed, seed_ns = poses[anchor], int(times[anchor])
        for i in path:
            frame = gap[i - 1]
            if frame is None or valid[i]:
                break
            if (result := tracker.refine_from_pose(name, frame, seed, seed_ns)) is None:
                break
            candidate, _ = result
            # 深度可能无法区分朝向，接回相邻有效帧时拒绝超过 90° 的翻转。
            turns = (np.trace(poses[j, :3, :3].T @ candidate[:3, :3]) for j in (i - 1, i + 1) if valid[j])
            if any(turn < 1 for turn in turns):
                break
            poses[i], valid[i] = candidate, True
            seed, seed_ns = candidate, int(times[i])
