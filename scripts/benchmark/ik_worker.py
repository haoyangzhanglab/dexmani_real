"""Run exactly one checked-out solver in an isolated interpreter."""

import argparse
import csv
import gzip
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pinocchio
import scipy
from scipy.spatial.transform import Rotation

from dexmani_real.config.control import EnvironmentConfig, WorkspaceBounds
from dexmani_real.config.xarm7 import ArmConfig
from dexmani_real.control import ik
from dexmani_real.geometry.pose import Pose
from dexmani_real.robot.commands import validate_arm_target
from dexmani_real.robot.model import XARM7_XHAND_RIGHT_URDF_PATH


def solver_for(params):
    arm = ArmConfig(
        joint_limit_lower=params["joint_limit_lower"],
        joint_limit_upper=params["joint_limit_upper"],
        max_joint_velocity_deg_per_s=params["max_joint_velocity_deg_per_s"],
    )
    arm.validate()
    environment = EnvironmentConfig(
        workspace=WorkspaceBounds(**params["workspace"]),
        eef_workspace_tolerance_m=params["eef_workspace_tolerance_m"],
    )
    return ik.IKSolver(
        arm,
        environment,
        target_speed=np.deg2rad(params["ik_target_speed_deg_s"]),
    )


def derivatives(q0, positions, clocks):
    """Infinity norms of divided differences at successive interval midpoints."""
    positions = np.asarray(positions)
    steps = np.max(np.abs(np.diff(positions, axis=0, prepend=[q0])), axis=1)
    result = [steps]
    values = positions
    # Subtract integer nanoseconds before converting to float.
    times = (clocks - clocks[0]) * 1e-9
    for order in (1, 2, 3):
        dt = np.diff(times)
        values = np.divide(
            np.diff(values, axis=0),
            dt[:, None],
            out=np.full((len(dt), 7), np.nan),
            where=dt[:, None] > 0,
        )
        times = (times[1:] + times[:-1]) / 2
        result.append(
            np.r_[np.full(min(order, len(clocks)), np.nan), np.max(abs(values), axis=1)]
        )
    return result


def checkout_revision(*paths):
    root = Path.cwd()
    if Path(ik.__file__).resolve() != root / "dexmani_real/control/ik.py":
        raise RuntimeError("IK module came from another checkout")
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--", "dexmani_real", "assets/robots", *paths]
    ):
        raise RuntimeError(
            "Benchmark requires a clean checkout of the code and model being measured"
        )
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def environment():
    sha = checkout_revision()
    urdf = XARM7_XHAND_RIGHT_URDF_PATH.relative_to(Path.cwd())
    return {
        "sha": sha,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pinocchio": pinocchio.__version__,
        "urdf": str(urdf),
        "urdf_git_blob": subprocess.check_output(
            ["git", "rev-parse", f"{sha}:{urdf}"], text=True
        ).strip(),
        "task_scale": ik.TASK_SCALE.tolist(),
        "joint_scale": ik.JOINT_SCALE.tolist(),
        "continuity_weight": ik.CONTINUITY_WEIGHT,
        "anchor_weight": ik.ANCHOR_WEIGHT,
        "max_nfev": ik.MAX_EVALUATIONS,
    }


def solve_segments(inputs, output):
    status: tuple[int | None, int] = (None, 0)
    optimizer = ik.least_squares

    def observe(*args, **kwargs):
        nonlocal status
        result = optimizer(*args, **kwargs)
        status = int(result.status), int(result.nfev)
        return result

    # Same transparent return-value observer in both versions, including timed calls.
    with (
        patch.object(ik, "least_squares", observe),
        np.load(inputs, allow_pickle=False) as archive,
        gzip.open(output, "wt") as stream,
    ):
        writer = None
        for idx, meta in enumerate(json.loads(str(archive["manifest"]))):
            config = meta["config"]
            solver = solver_for(config)
            speed = np.deg2rad(
                min(
                    config["ik_target_speed_deg_s"],
                    config["max_joint_velocity_deg_per_s"],
                )
            )
            workspace = WorkspaceBounds(**config["workspace"]).as_array()
            tolerance = config["eef_workspace_tolerance_m"]
            q0 = solver.measured_reference(archive[f"{idx}_q0"])
            command = q0.copy()
            period = 1 / meta["hz"]
            clocks = archive[f"{idx}_clock_ns"]
            pin, fk = solver.fk.pin, solver.fk
            goals = archive[f"{idx}_targets"]
            first = solver.compute_eef_pose_base(q0)
            for _ in range(3):
                solver.solve(first, q0, q0, h=period)
            rows, positions = [], []
            for i, (stamp, goal) in enumerate(zip(clocks, goals, strict=True)):
                dt = (stamp - clocks[i - 1]) * 1e-9 if i else period
                h = min(dt, period)
                bounded = np.clip(goal[:3], *workspace.T)
                target = Pose(bounded, goal[3:])
                # Independent, pre-step LOCAL spectrum, outside the timed region for both.
                local = pin.computeFrameJacobian(
                    fk.model, fk.data, command, fk.eef_frame_id, pin.LOCAL
                )
                singular = np.linalg.svd(
                    ik.TASK_SCALE[:, None] * local, compute_uv=False
                )
                sigma = singular[-1]
                condition = (
                    max(singular[0], 1.0) / 1e-12
                    if sigma <= 1e-12
                    else singular[0] / sigma
                )
                previous = command
                status = (None, 0)
                start = perf_counter_ns()
                result = solver.solve(target, command, q0, h=h)
                latency = (perf_counter_ns() - start) * 1e-6
                accepted = result.qpos is not None
                if accepted:
                    command = result.qpos
                    validate_arm_target(
                        command,
                        np.maximum(config["joint_limit_lower"], previous - speed * h),
                        np.minimum(config["joint_limit_upper"], previous + speed * h),
                    )
                actual = fk.forward(command)
                if accepted and (
                    np.any(actual[:3, 3] < workspace[:, 0] - tolerance)
                    or np.any(actual[:3, 3] > workspace[:, 1] + tolerance)
                ):
                    raise AssertionError("accepted FK outside workspace")
                relative = pin.Quaternion(*target.q).matrix().T @ actual[:3, :3]
                scipy_status, nfev = status
                row = {
                    "source": meta["source"],
                    "scenario": meta["scenario"],
                    "segment": meta["segment"],
                    "frame": i,
                    "control_ns": int(stamp),
                    "h_s": h,
                    "accepted": int(accepted),
                    "status": scipy_status,
                    "nfev": nfev,
                    "reason": result.reason,
                    "latency_ms": latency,
                    "pos_mm": 1000 * np.linalg.norm(actual[:3, 3] - bounded),
                    "rot_deg": np.rad2deg(Rotation.from_matrix(relative).magnitude()),
                    "projected_mm": 1000 * np.linalg.norm(bounded - goal[:3]),
                    "sigma": sigma,
                    "condition": condition,
                }
                row.update({f"q{j + 1}": value for j, value in enumerate(command)})
                positions.append(command.copy())
                rows.append(row)
            rates = derivatives(q0, positions, clocks)
            for row, metrics in zip(rows, zip(*rates), strict=True):
                row.update(
                    zip(
                        ("step_rad", "vel_rad_s", "acc_rad_s2", "jerk_rad_s3"),
                        metrics,
                    )
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    version = environment()
    solve_segments(args.inputs, args.output)
    print(json.dumps(version))
