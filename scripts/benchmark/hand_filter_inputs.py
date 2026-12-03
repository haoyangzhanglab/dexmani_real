"""Read-only control-rate Raw streams and reproducible XHand-derived HTS gestures."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from dexmani_real.config.teleop import HandRetargetingConfig
from dexmani_real.config.xhand import HandConfig
from dexmani_real.data.raw import RawReader
from dexmani_real.geometry.hand import (
    FINGER_CHAINS,
    HandGeometryRejected,
    hand_lengths,
    prepare_landmarks,
)
from dexmani_real.teleop.retargeting.landmarks import HandCalibration
from dexmani_real.teleop.retargeting.solver import HandRetargeter

SYNTHETIC_WRIST_ORIGIN = np.array([0.0065, 0.004, 0.0])


@dataclass
class Episode:
    name: str
    source: str
    split: str
    points: np.ndarray
    stamps: np.ndarray
    ids: np.ndarray
    controls: np.ndarray
    starts: np.ndarray
    initial: np.ndarray  # measured at episode start, last submitted hand target on resume
    config: HandRetargetingConfig
    hand: HandConfig
    calibration: HandCalibration
    period_ns: int
    clean: np.ndarray | None = None
    contact: np.ndarray | None = None
    dense: np.ndarray | None = None
    tactile_ns: np.ndarray | None = None

    def segments(self):
        return zip(self.starts, np.r_[self.starts[1:], len(self.points)], strict=True)


def read_episode(path: Path, split: str):
    with RawReader(path) as r:
        if r.meta["collection_source"] != "teleop":
            raise ValueError(f"{path.name}: absolute replay requires ordinary VR teleop")
        tactile = {"hand_contact", "hand_tactile_force"}.issubset(r.data_file)
        timing = r.read_timing(source_clocks=("hand_ns",))
        tactile_ns = timing["tactile_aggregate_ns"] if tactile else None
        if tactile_ns is not None:
            available = tactile_ns[tactile_ns != 0]
            if (available < 0).any() or (np.diff(available) < 0).any() or (tactile_ns > timing["observation_ns"]).any():
                raise ValueError(f"{path.name}: invalid aggregate tactile clock")
        params = json.loads(r.meta["effective_parameters"])
        cal = params["hand_retargeting_calibration"]
        stamps = r["vr_landmarks_recv_ts_ns"][:].astype(np.int64)
        ids = r["vr_landmarks_sequence_id"][:].astype(np.int64)
        starts = r.segment_starts
        if np.any((stamps <= 0) | (stamps > timing["observation_ns"]) | (ids <= 0)):
            raise ValueError(f"{path.name}: invalid landmark source clock or sequence")
        for lo, hi in zip(starts, np.r_[starts[1:], len(ids)], strict=True):
            ds, dt = np.diff(ids[lo:hi]), np.diff(stamps[lo:hi])
            if np.any((ds < 0) | (dt < 0) | ((ds == 0) & (dt != 0))):
                raise ValueError(f"{path.name}: inconsistent landmark packet timeline")
        initial = r["hand_qpos"][starts.tolist()]
        if len(starts) > 1:
            initial[1:] = r["action_hand_joint_target"][(starts[1:] - 1).tolist()]
        return Episode(
            f"{path.parent.name}/{path.name}",
            "Raw",
            split,
            r["vr_landmarks"][:],
            stamps,
            ids,
            timing["control_ns"],
            starts,
            initial,
            HandRetargetingConfig(**params["hand_retargeting"]),
            HandConfig(
                qpos_min_rad=tuple(params["hand"]["qpos_min_rad"]),
                qpos_max_rad=tuple(params["hand"]["qpos_max_rad"]),
            ),
            HandCalibration(np.array(cal["bone_lengths"]), cal["palm_width"]),
            round(1e9 / r.control_hz),
            contact=np.linalg.norm(r["hand_contact"][:], axis=-1) if tactile else None,
            dense=np.max(np.linalg.norm(r["hand_tactile_force"][:], axis=-1), axis=-1) if tactile else None,
            tactile_ns=tactile_ns,
        )


def palm_stream(ep):
    palm = np.full(ep.points.shape, np.nan)
    for i, frame in enumerate(ep.points):
        try:
            points = prepare_landmarks(frame)
            ep.calibration.calibrated_directions(points, ep.config.bone_length_tolerance)
            palm[i] = points
        except HandGeometryRejected:
            continue
    return palm


def quiet_frames(ep, palm):
    """Fixed mask shared across modes. Eight frames, evaluated on unfiltered input."""
    quiet = np.zeros(len(palm), dtype=bool)
    reference = palm if ep.clean is None else ep.clean
    threshold = 0.003 if ep.clean is None else 1e-10
    for lo, hi in ep.segments():
        for i in range(lo + 7, hi):
            tips = reference[i - 7 : i + 1, FINGER_CHAINS[:, -1]]
            if np.linalg.norm(tips - tips.mean(axis=0), axis=-1).max() <= threshold:
                quiet[i] = True
    return quiet


def make_skeleton_mapper(r):
    base = r.fk.neutral_joint_geometry()[0][0]

    def skeleton(q):
        positions = r.fk.forward(q, r._finger_frame_ids)[:, :3, 3].reshape(5, 3, 3)
        p = np.zeros((21, 3))
        p[FINGER_CHAINS[0]] = np.vstack((base, positions[0]))
        for chain, (mcp, pip, tip) in zip(FINGER_CHAINS[1:], positions[1:], strict=True):
            p[chain] = [mcp, pip, 0.5 * (pip + tip), tip]
        p[1:] -= SYNTHETIC_WRIST_ORIGIN
        return p

    return skeleton


def synthetic():
    hand = HandConfig()
    config = HandRetargetingConfig()
    r = HandRetargeter(config, hand)
    home = hand.home_qpos_rad
    limits = r.limits
    open_q = np.clip(np.zeros(12), *limits.T)
    fist = np.minimum(np.maximum(np.full(12, 1.55), limits[:, 0]), limits[:, 1])
    fist[3] = 0
    point = fist.copy()
    point[3:6] = open_q[3:6]
    tips = r.fk.fingertip_frame_ids

    def pinch(fingers):
        def cost(q):
            pos = r.fk.forward(q, tips)[:, :3, 3]
            # Finite 12 mm separation along the palm span.
            gaps = pos[0] - pos[fingers] - np.array([0, 0.012, 0])
            return np.r_[gaps.ravel(), 0.001 * (q - home)]

        return least_squares(cost, home, bounds=limits.T, max_nfev=150).x

    poses = {
        "open": open_q,
        "fist": fist,
        "point": point,
        "index_pinch": pinch([1]),
        "middle_pinch": pinch([2]),
        "precision": pinch([1, 2]),
        "power": 0.8 * fist + 0.2 * home,
    }
    skeleton = make_skeleton_mapper(r)
    lengths = hand_lengths(prepare_landmarks(skeleton(open_q)))
    cal = HandCalibration(lengths[:15].reshape(5, 3), lengths[-1])
    # Each fresh trajectory begins with a settled open hand. Three independent
    # close/open repetitions provide both hold and transient windows.
    episodes = []
    for number, (name, goal) in enumerate(poses.items()):
        q = np.repeat(open_q[None, :], 6 * 24, axis=0)
        for start in (24, 72, 120):
            q[start : start + 24] = goal
        clean = np.array([skeleton(qi) for qi in q])
        rng = np.random.default_rng(9137 + number)
        stamps = 1_000_000_000 + np.cumsum(rng.integers(57_000_000, 68_000_001, len(q)))
        episodes.append(
            Episode(
                name,
                "Synthetic",
                "challenge",
                clean + rng.normal(0, 0.00045, clean.shape),
                stamps,
                np.arange(1, len(q) + 1),
                stamps.copy(),
                np.array([0]),
                open_q[None],
                config,
                hand,
                cal,
                62_500_000,
                clean,
            )
        )
    return episodes
