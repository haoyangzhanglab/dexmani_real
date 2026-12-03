"""Paired physical replay of native dexmani_sim MultiGrasp scenes."""

import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
from dexmani_sim import DATA_DIR
from dexmani_sim.envs import MultiGrasp
from dexmani_sim.envs.config import reset_replay_env_kwargs
from dexmani_sim.envs.lifecycle import open_env

from dexmani_real.config.teleop import HandRetargetingConfig
from dexmani_real.config.xhand import HandConfig
from dexmani_real.robot.model import XHAND_SDK_JOINT_NAMES
from dexmani_real.teleop.retargeting.landmarks import (
    HandCalibration,
    hand_lengths,
    prepare_landmarks,
)
from dexmani_real.teleop.retargeting.solver import HandRetargeter

from .hand_filter_inputs import make_skeleton_mapper


def retarget_actions(actions, period_ns, seed, params):
    hand, config = HandConfig(), HandRetargetingConfig()
    base = HandRetargeter(config, hand)
    skeleton = make_skeleton_mapper(base)
    start_hand = np.clip(np.zeros(12), *base.limits.T)
    lengths = hand_lengths(prepare_landmarks(skeleton(start_hand)))
    frames = np.array([skeleton(q[7:]) for q in actions])
    frames += np.random.default_rng(seed).normal(0, 0.00045, frames.shape)
    streams = {"native": actions}
    counts = {}
    for mode in ("none", "one_euro"):
        cfg = replace(
            config,
            landmark_filter=mode,
            landmark_filter_min_cutoff_hz=params[0],
            landmark_filter_beta=params[1],
            landmark_filter_derivative_cutoff_hz=params[2],
        )
        solver = HandRetargeter(cfg, hand)
        solver.calibration = HandCalibration(lengths[:15].reshape(5, 3), lengths[-1])
        last = start_hand.copy()
        solver.reset(last, timestamp_ns=1)
        stream = actions.copy()
        rejected = 0
        for i, points in enumerate(frames):
            stamp = 1 + (i + 1) * period_ns
            q, _ = solver.retarget(points, timestamp_ns=stamp, filter_timestamp_ns=stamp, sequence_id=i + 1)
            if q is None:
                rejected += 1
            else:
                if np.max(np.abs(q - last)) > cfg.max_joint_speed_rad_s * period_ns * 1e-9 + 1e-8:
                    raise ValueError("unexpected joint speed in physical replay")
                solver.commit(q, timestamp_ns=stamp)
                last = q
            stream[i, 7:] = last
        streams[mode] = stream
        counts[mode] = rejected
    return streams, start_hand, counts


def run_scene(actions, scene, seed, start_hand):
    with open_env(
        MultiGrasp,
        render_mode="rgb_array",
        record_video=False,
        control_mode="joint",
        observation_keys=["joint_state"],
        **reset_replay_env_kwargs(scene),
    ) as env:
        env._replay_table_height_offset = scene.get("table_height_offset")
        env._replay_episode_physics = scene["physics"]
        env._replay_reset_info = scene["reset_replay"]
        env.reset(seed=seed, options={"observe": False})
        if tuple(env.robot.hand_joint_names) != XHAND_SDK_JOINT_NAMES:
            raise ValueError("simulation SDK joint order differs")
        if start_hand is not None:
            initial = env.robot.get_qpos().copy()
            initial[7:] = start_hand
            env.robot.set_qpos(initial)
        initial_objects = np.r_[env.ball.get_pose().p, env.callbell.get_pose().p]
        peak = np.full(2, -np.inf)
        first_lift = [None, None]
        failed = truncated = False
        for i, action in enumerate(actions):
            _, _, _, trunc, info = env.step_physics(action, collect_tactile=False)
            height = np.array([env.ball.get_pose().p[2], env.callbell.get_pose().p[2]]) - env.table_surface_z
            peak = np.maximum(peak, height)
            for j, threshold in enumerate((0.10, 0.15)):
                if first_lift[j] is None and height[j] >= threshold:
                    first_lift[j] = i + 1
            failed |= bool(info["failed"])
            truncated |= bool(trunc)
        return {
            "success": bool(info["success"]),
            "failed": failed,
            "truncated": truncated,
            "peak_ball_bell_height_m": peak.tolist(),
            "first_lift_frames": first_lift,
            "final_ball_bell_height_m": height.tolist(),
        }, initial_objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()
    params = json.loads((args.directory / "metadata.json").read_text())["params"]
    paths = sorted((DATA_DIR / "episodes/multi_grasp/succeeded_episode").glob("*.h5"))[: args.count]
    if len(paths) < args.count:
        raise ValueError("insufficient recorded MultiGrasp scenes")
    results = {}
    for path in paths:
        with h5py.File(path, "r") as f:
            if f.attrs["task_name"] != "multi_grasp" or f.attrs["action_space"] != "joint":
                raise ValueError(f"incompatible trace: {path.name}")
            actions = f["action"][:].astype(float)
            seed, dt = int(f.attrs["seed"]), float(f.attrs["dt"])
            scene = json.loads(f.attrs["scene_info_json"])
        streams, initial, counts = retarget_actions(actions, round(dt * 1e9), seed, params)
        results[path.name] = {"seed": seed, "frames": len(actions), "dt": dt, "rejected": counts}
        positions = []
        for mode, stream in streams.items():
            result, pos = run_scene(stream, scene, seed, None if mode == "native" else initial)
            results[path.name][mode] = result
            positions.append(pos)
        np.testing.assert_allclose(positions[1], positions[2], atol=1e-6, rtol=0)
        print(path.name, {m: results[path.name][m]["success"] for m in streams}, flush=True)
    sha = subprocess.check_output(["git", "-C", str(DATA_DIR.parent), "rev-parse", "HEAD"], text=True).strip()
    (args.directory / "multigrasp.json").write_text(
        json.dumps({"sim_git": sha, "params": params, "results": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
