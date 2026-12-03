"""Freeze Cartesian requests, start states and clocks once for both IK versions."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.config.control import WorkspaceBounds
from dexmani_real.config.real import RealConfig
from dexmani_real.config.teleop import TeleopConfig
from dexmani_real.control.actions import ActionResult
from dexmani_real.control.ik import IKSolver
from dexmani_real.data.raw import RawReader, discover_episode_dirs
from dexmani_real.teleop.vr import VRController, VRTarget


def settings(config):
    return {
        "joint_limit_lower": list(config.arm.joint_limit_lower),
        "joint_limit_upper": list(config.arm.joint_limit_upper),
        "max_joint_velocity_deg_per_s": config.arm.max_joint_velocity_deg_per_s,
        "workspace": asdict(config.environment.workspace),
        "eef_workspace_tolerance_m": config.environment.eef_workspace_tolerance_m,
        "ik_target_speed_deg_s": config.motion.ik_target_speed_deg_s,
    }


def solver_for(params, **regularization):
    config = RealConfig()
    arm = replace(
        config.arm,
        **{
            key: params[key]
            for key in (
                "joint_limit_lower",
                "joint_limit_upper",
                "max_joint_velocity_deg_per_s",
            )
        },
    )
    arm.validate()
    environment = replace(
        config.environment,
        workspace=WorkspaceBounds(**params["workspace"]),
        eef_workspace_tolerance_m=params["eef_workspace_tolerance_m"],
    )
    return IKSolver(
        arm,
        environment,
        target_speed=np.deg2rad(params["ik_target_speed_deg_s"]),
        **regularization,
    )


def raw_segments(root):
    for episode in discover_episode_dirs(root):
        with RawReader(episode) as reader:
            if reader.meta["collection_source"] not in (
                "teleop",
                "dagger_intervention",
            ):
                raise ValueError(f"{episode.name} lacks a VR recording source")
            recorded = json.loads(reader.meta["effective_parameters"])
            params = {
                key: recorded["arm"][key]
                for key in (
                    "joint_limit_lower",
                    "joint_limit_upper",
                    "max_joint_velocity_deg_per_s",
                )
            }
            params.update(
                recorded["environment"],
                ik_target_speed_deg_s=recorded["motion"]["ik_target_speed_deg_s"],
            )
            solver = solver_for(params)
            teleop = TeleopConfig(**recorded["teleop"])
            if reader.control_hz != teleop.control_hz:
                raise ValueError(f"{episode.name} has inconsistent control frequencies")
            mapper = VRController(
                SimpleNamespace(solver=solver),
                None,
                teleop,
                recorded["vr_to_robot_rotation"],
            )
            clocks = reader.read_timing(source_clocks=("arm_ns",))
            wrist_clock = reader["vr_wrist_recv_ts_ns"][:].astype(np.int64)
            if (
                np.any(wrist_clock <= 0)
                or np.any(np.diff(wrist_clock) < 0)
                or np.any(wrist_clock > clocks["observation_ns"])
            ):
                raise ValueError(f"{episode.name} has invalid wrist receive times")
            pos, quat, q, submitted = (
                reader[key][:]
                for key in (
                    "vr_wrist_pos",
                    "vr_wrist_quat_wxyz",
                    "arm_qpos",
                    "action_arm_joint_target",
                )
            )
            if not all(
                np.isfinite(a).all() for a in (q, submitted, pos, quat)
            ) or np.any(np.abs(np.linalg.norm(quat, axis=1) - 1) > 1e-4):
                raise ValueError(f"{episode.name} has invalid arm/wrist rows")
            starts = reader.segment_starts
            digest = hashlib.sha256()
            for array in (q, submitted, pos, quat, wrist_clock, clocks, starts):
                digest.update(array.tobytes())
            digest.update(reader.meta["effective_parameters"].encode())
            for start, end in zip(
                starts, np.r_[starts[1:], reader.num_frames], strict=True
            ):
                mapper.reset(
                    SimpleNamespace(
                        arm={"qpos": q[start : start + 1]},
                        vr={"wrist_pos": pos[start], "wrist_quat_wxyz": quat[start]},
                    )
                )
                targets = []
                for i in range(start, end):
                    stamp = int(clocks["control_ns"][i])
                    goal, discarded = mapper._wrist_target(
                        pos[i], quat[i], control_ns=stamp
                    )
                    targets.append(np.r_[goal.p, goal.q])
                    # An identical re-submission cannot establish that a fresh intent was accepted.
                    fresh = i == start or not np.array_equal(
                        submitted[i], submitted[i - 1]
                    )
                    action = ActionResult(
                        submitted[i] if fresh else None, None, eef_pose=goal
                    )
                    mapper.commit(
                        SimpleNamespace(arm_qpos=submitted[i]),
                        VRTarget(action, q[start], discarded, None),
                        arm_published_ns=stamp,
                        submit_end_ns=stamp,
                    )
                meta = {
                    "source": "Raw",
                    "scenario": str(reader.meta["task_label"]),
                    "segment": f"{episode.parent.name}/{episode.name}/{start}-{end}",
                    "rows": [int(start), int(end)],
                    "hz": reader.control_hz,
                    "config": params,
                    "termination": str(reader.meta["termination_reason"]),
                    "teleop": asdict(teleop),
                    "source_fields_sha256": digest.hexdigest(),
                    "repeated_commands": int(
                        np.all(np.diff(submitted[start:end], axis=0) == 0, axis=1).sum()
                    ),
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
    params = settings(cfg)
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
        rot = Rotation.from_quat(start[[4, 5, 6, 3]])
        goals = []
        for i, phase in enumerate(t):
            # Translation, rotation, then both in one continuous track.
            dx = 0.035 * np.sin(phase) if i < n // 4 or i >= n // 2 else 0.0
            angle = 0.20 * np.sin(phase) if i >= n // 4 else 0.0
            quat = (rot * Rotation.from_rotvec([0.0, angle, 0.0])).as_quat()
            goals.append(
                np.r_[start[:3] + [dx, 0.5 * dx, 0.2 * dx], quat[[3, 0, 1, 2]]]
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
    manifest = []
    arrays = {}
    for i, (meta, data) in enumerate(segments):
        manifest.append(meta)
        for key, values in data.items():
            arrays[f"{i}_{key}"] = np.asarray(values)
    np.savez_compressed(output, manifest=json.dumps(manifest, sort_keys=True), **arrays)
