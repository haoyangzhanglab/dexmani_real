"""按 Raw 相机来源跟踪，并在同一连续段内保持或修补短缺口。"""

import numpy as np

from dexmani_real.utils.timing import sample_is_fresh

GAP_WINDOW_NS = 1_000_000_000


def hold_recent_scene(segment_starts, poses, timing, quality, valid, observed, source_fresh, max_age_s) -> dict[int, int]:
    """检查当前来源的时效，缺失时暂时沿用同段已观测过的完整场景。"""
    sequences, stamps = timing["camera_sequence"], timing["camera_ns"]
    observation_ns = timing["observation_ns"]
    no_quality: tuple[dict[str, float | int | None], ...] = tuple({} for _ in range(valid.shape[1]))
    held_rows: dict[int, int] = {}
    source = None
    for row in range(len(poses)):
        if row in segment_starts:
            source = None
        # 同一相机帧可对应多个控制行，来源时间戳始终相同。
        if not source_fresh[row]:
            valid[row] = False
            quality[row] = no_quality
            continue
        if observed[row]:
            # 段首重复的相机帧仍属于上一段。
            if row == 0 or sequences[row] != sequences[row - 1]:
                source = row
        elif (
            not valid[row].all() and source is not None
            and sample_is_fresh(stamps[source], max_age_s, observation_ns[row])
        ):
            poses[row] = poses[source]
            valid[row] = True
            quality[row] = no_quality
            held_rows[row] = int(sequences[source])
    return held_rows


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


def annotate_episode(reader, tracker, template, prompts, timing, *, camera, depth, segment_starts,
                     hoi_max_age_s, repair_gaps):
    """每个相机来源只跟踪一次，在控制行上分别核对时效与短时保持。"""
    from cordvip_geometry import RGBDFrame

    sequence = timing["camera_sequence"]
    fresh = timing["observation_ns"] - timing["camera_ns"] < int(hoi_max_age_s * 1e9)
    first = np.r_[True, sequence[1:] != sequence[:-1]]
    source = np.cumsum(first) - 1
    times = timing["camera_ns"][first]
    names = template["object_names"].tolist()
    poses = np.full((len(times), len(names), 4, 4), np.nan, np.float32)
    direct = np.zeros(poses.shape[:2], bool)
    valid = np.zeros_like(direct)
    quality = []
    repaired: dict[str, list[int]] = {}
    segment_starts = set(segment_starts)

    for row, rgb in enumerate(reader.iter_rgb_frames(timing)):
        if repair_gaps and row in segment_starts:
            # Raw 以第 0 行开段。即使段首复用上一段的相机帧，也先清空锚点。
            anchors = [-1] * len(names)
            gaps: list[list] = [[] for _ in names]
        if not first[row]:
            continue
        index = int(source[row])
        frame = RGBDFrame.from_camera(
            camera, {"rgb": rgb, "depth": depth[row], "timestamp_ns": times[index]},
            source_sequence=sequence[row],
        )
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

    # 回补不能成为短时保持的新锚点。保留逐行的原始接受情况。
    observed = direct.all(axis=1)[source]
    accepted = dict(zip(names, direct[source].sum(axis=0).tolist(), strict=True))
    print(f"{reader.path}：直接接受 {observed.sum()}/{len(timing)} 行完整场景；逐物体 {accepted}")
    poses, valid = poses[source], valid[source]
    row_quality = [tuple(quality[index]) for index in source]
    held_rows = hold_recent_scene(
        segment_starts, poses, timing, row_quality, valid, observed, fresh, hoi_max_age_s,
    )
    provenance: dict = {"short_hold": {"max_age_s": hoi_max_age_s, "held_rows": held_rows}}
    if repair_gaps:
        if held_rows and repaired:
            # 同一序列的重复行可能只在部分行被整场景保持覆盖。
            fresh[list(held_rows)] = False
            retained = set(sequence[fresh])
            repaired = {
                name: kept for name, seqs in repaired.items()
                if (kept := [seq for seq in seqs if seq in retained])
            }
        provenance["offline_backtrack"] = repaired
        print(f"{reader.path}：补回 {sum(map(len, repaired.values()))} 个物体位姿")
    if held_rows:
        print(f"{reader.path}：短时保持 {len(held_rows)} 行物体点云")
    return poses, row_quality, valid, provenance
