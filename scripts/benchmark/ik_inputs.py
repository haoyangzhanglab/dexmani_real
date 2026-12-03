"""Freeze Cartesian requests, start states and clocks once for both IK versions."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from ik_worker import checkout_revision, solver_for
from scipy.spatial.transform import Rotation

from dexmani_real.config.real import RealConfig
from dexmani_real.config.teleop import TeleopConfig
from dexmani_real.data.raw import (
    RawReader,
    discover_episode_dirs,
    robot_recording_parameters,
)
from dexmani_real.geometry.pose import WXYZ_TO_XYZW, XYZW_TO_WXYZ
from dexmani_real.teleop.vr import WristMapping


def settings(recorded):
    return {
        **{
            key: recorded["arm"][key]
            for key in (
                "joint_limit_lower",
                "joint_limit_upper",
                "max_joint_velocity_deg_per_s",
            )
        },
        **recorded["environment"],
        "ik_target_speed_deg_s": recorded["motion"]["ik_target_speed_deg_s"],
    }


def raw_segments(root):
    for episode in discover_episode_dirs(root):
        with RawReader(episode) as reader:
            source = reader.meta["collection_source"]
            if source not in ("teleop", "dagger_intervention"):
                raise ValueError(f"{episode.name} lacks a VR recording source")
            recorded = json.loads(reader.meta["effective_parameters"])
            params = settings(recorded)
            solver = solver_for(params)
            teleop = TeleopConfig(**recorded["teleop"])
            if reader.control_hz != teleop.control_hz:
                raise ValueError(f"{episode.name} has inconsistent control frequencies")
            teleop.validate()
            rotation = Rotation.from_matrix(recorded["vr_to_robot_rotation"])
            clocks = reader.read_timing(source_clocks=("arm_ns",))
            wrist_clock = reader["vr_wrist_recv_ts_ns"][:].astype(np.int64)
            if (
                np.any(wrist_clock <= 0)
                or np.any(np.diff(wrist_clock) < 0)
                or np.any(wrist_clock > clocks["observation_ns"])
            ):
                raise ValueError(f"{episode.name} has invalid wrist receive times")
            pos, quat, q, arm, hand = (
                reader[key][:]
                for key in (
                    "vr_wrist_pos",
                    "vr_wrist_quat_wxyz",
                    "arm_qpos",
                    "action_arm_joint_target",
                    "action_hand_joint_target",
                )
            )
            if not all(
                np.isfinite(a).all() for a in (q, arm, hand, pos, quat)
            ) or np.any(np.abs(np.linalg.norm(quat, axis=1) - 1) > 1e-4):
                raise ValueError(
                    f"{episode.name} has invalid wrist, feedback or submitted command rows"
                )
            starts = reader.segment_starts
            if not len(starts):
                raise ValueError(f"{episode.name} contains no recorded frames")
            for start, end in zip(
                starts, np.r_[starts[1:], reader.num_frames], strict=True
            ):
                wrist = WristMapping(
                    solver, teleop, rotation, q[start], pos[start], quat[start]
                )
                targets = []
                held = 0
                for i in range(start, end):
                    goal, discarded = wrist.target(
                        pos[i], quat[i], control_ns=int(clocks["control_ns"][i])
                    )
                    targets.append(np.r_[goal.p, goal.q])
                    # DAgger writes accepted expert targets only. Teleop can reissue the complete arm/hand command.
                    if (
                        source == "teleop"
                        and i > start
                        and np.array_equal(arm[i], arm[i - 1])
                        and np.array_equal(hand[i], hand[i - 1])
                    ):
                        held += 1
                    else:
                        goal.p = np.clip(goal.p, *solver.workspace.T)
                        wrist.accept(goal, discarded)
                meta = {
                    "source": "Raw",
                    "scenario": str(reader.meta["task_label"]),
                    "segment": f"{episode.parent.name}/{episode.name}/{start}-{end}",
                    "rows": [int(start), int(end)],
                    "hz": reader.control_hz,
                    "config": params,
                    "termination": str(reader.meta["termination_reason"]),
                    "teleop": asdict(teleop),
                    "inferred_hold_frames": held,
                    "collection_source": source,
                    "vr_to_robot_rotation": recorded["vr_to_robot_rotation"],
                }
                yield (
                    meta,
                    {
                        "q0": q[start],
                        "targets": targets,
                        "clock_ns": clocks["control_ns"][start:end],
                        "arm_ns": clocks["arm_ns"][start:end],
                        "wrist_ns": wrist_clock[start:end],
                    },
                )


def synthetic_segments():
    cfg = RealConfig()
    params = settings(robot_recording_parameters(cfg, action_mode="eef"))
    solver = solver_for(params)
    home = np.array(cfg.arm.home_qpos)
    hz = cfg.teleop.control_hz
    period = round(1e9 / hz)

    def track(scenario, name, q0, targets, intervals=None):
        clock = np.arange(len(targets), dtype=np.int64) * period
        if intervals is not None:
            clock = np.cumsum(intervals, dtype=np.int64)
        return (
            {
                "source": "Synthetic",
                "scenario": scenario,
                "segment": name,
                "hz": hz,
                "config": params,
            },
            {"q0": q0, "targets": targets, "clock_ns": clock},
        )

    def pose(q):
        value = solver.compute_eef_pose_base(q)
        return np.r_[value.p, value.q]

    def cartesian(n):
        t = np.linspace(0, 4 * np.pi, n)
        start = pose(home)
        rot = Rotation.from_quat(start[3:][WXYZ_TO_XYZW])
        goals = []
        for i, phase in enumerate(t):
            # Translation, rotation, then both in one continuous track.
            dx = 0.035 * np.sin(phase) if i < n // 4 or i >= n // 2 else 0.0
            angle = 0.20 * np.sin(phase) if i >= n // 4 else 0.0
            quat = (rot * Rotation.from_rotvec([0.0, angle, 0.0])).as_quat()
            goals.append(
                np.r_[start[:3] + [dx, 0.5 * dx, 0.2 * dx], quat[XYZW_TO_WXYZ]]
            )
        return np.asarray(goals)

    yield track("Normal", "translation-rotation-mixed", home, cartesian(97))
    # Same FK as HOME to < 1e-7, with a different elbow swivel. Both follow identical goals.
    elbow = np.array(
        [
            -0.75756657,
            0.05749557,
            0.75,
            0.41714815,
            -3.14898929,
            1.19547637,
            -0.03511675,
        ]
    )
    goals = cartesian(321)
    for name, q0 in (("elbow-home", home), ("elbow-alternate", elbow)):
        yield track("Redundancy", name, q0, goals)

    near = np.array(
        [1.300206, -0.001540, -1.810436, 1.137279, -2.419830, -0.287517, -1.872714]
    )
    for start, end, name in ((0.24, 0, "enter-exit"), (0, 0.24, "exit-return")):
        path = np.tile(near, (121, 1))
        path[:, 1] += (
            start + (end - start) * np.sin(np.linspace(0, np.pi, len(path))) ** 2
        )
        yield track("Near-singularity", name, path[0], [pose(q) for q in path])

    goals = np.tile(pose(home), (81, 1))
    goals[:, 2] -= 0.19 * np.sin(np.linspace(0, np.pi, len(goals))) ** 2
    yield track("Workspace", "leave-and-reverse", home, goals)
    # Fault fixture: this state would fail VR start admission. Exercise solve's final-FK rejection.
    outside = home.copy()
    outside[1] += 0.65
    yield track(
        "Workspace",
        "outside-start-probe",
        outside,
        [pose(outside), pose(outside), pose(home)],
    )

    for name, direction in (("lower", -1), ("upper", 1), ("opposing-limits", 1)):
        q0 = home.copy()
        q0[0] = direction * (2 * np.pi - 0.003)
        path = np.tile(q0, (65, 1))
        swing = 0.16 * np.sin(np.linspace(0, 2 * np.pi, len(path)))
        path[:, 0] += direction * swing
        if name == "opposing-limits":
            q0[6] = -2 * np.pi + 0.003
            path[:, 6] = q0[6] - swing
        yield track("Joint boundary", name, q0, [pose(q) for q in path])

    goals = cartesian(97)
    intervals = np.resize(
        np.array([period, period // 2, period * 3 // 4, period, period]), len(goals)
    )
    intervals[::16] = 3 * period
    intervals[20::37] = 0
    yield track("Timing", "jitter-delay-zero", home, goals, intervals)


def freeze(output: Path, roots):
    segments = list(synthetic_segments())
    for root in roots:
        segments.extend(raw_segments(root))
    if len({(meta["source"], meta["segment"]) for meta, _ in segments}) != len(
        segments
    ):
        raise ValueError(
            "duplicate input segment; check for overlapping Raw directories"
        )
    manifest = []
    arrays = {}
    for i, (meta, data) in enumerate(segments):
        clock = np.asarray(data["clock_ns"])
        intervals = np.diff(clock) * 1e-9
        manifest.append(
            dict(
                meta,
                frames=len(clock),
                period_s=1 / meta["hz"],
                interval_range_s=[intervals.min(), intervals.max()]
                if len(intervals)
                else [],
            )
        )
        for key, values in data.items():
            arrays[f"{i}_{key}"] = np.asarray(values)
    np.savez_compressed(output, manifest=json.dumps(manifest, sort_keys=True), **arrays)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("raw", nargs="*", type=Path)
    args = parser.parse_args()
    revision = checkout_revision("scripts/benchmark")
    print(
        json.dumps(
            {"input_builder_sha": revision, "segments": freeze(args.output, args.raw)}
        )
    )
