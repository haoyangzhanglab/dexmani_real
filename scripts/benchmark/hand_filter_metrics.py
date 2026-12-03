"""Frame-aligned geometry, XHand FK, motion and latency measurements."""

from dataclasses import replace
from time import perf_counter_ns

import nlopt
import numpy as np

from dexmani_real.teleop.retargeting.filtering import (
    MAX_SAMPLE_GAP_NS,
    HandLandmarkFilter,
    OneEuroFilter,
    OneEuroState,
)
from dexmani_real.teleop.retargeting.landmarks import (
    FINGER_CHAINS,
    HandGeometryRejected,
)
from dexmani_real.teleop.retargeting.solver import HandRetargeter


class SphericalDirections(OneEuroFilter):
    """Offline comparator. Use geodesic speed and shortest-arc interpolation."""

    def propose(self, value, *, timestamp_ns, previous):
        if previous is None or timestamp_ns - previous.timestamp_ns > MAX_SAMPLE_GAP_NS:
            return OneEuroState(timestamp_ns, value, value, np.zeros_like(value[..., :1]))
        dt = (timestamp_ns - previous.timestamp_ns) * 1e-9
        if dt <= 0:
            raise HandGeometryRejected("non-increasing direction timestamp")

        def angle(a, b):
            return np.arctan2(
                np.linalg.norm(np.cross(a, b), axis=-1, keepdims=True), (a * b).sum(axis=-1, keepdims=True)
            )

        alpha = self._alpha(self.derivative_cutoff_hz, dt)
        speed = alpha * angle(previous.raw, value) / dt + (1 - alpha) * previous.derivative
        fraction = self._alpha(self.min_cutoff_hz + self.beta * speed, dt)
        start = previous.filtered
        arc = angle(start, value)
        if np.any(np.pi - arc < 1e-6):
            raise HandGeometryRejected("ambiguous antipodal direction")
        # sinc ratios also cover coincident directions.
        w0 = (1 - fraction) * np.sinc((1 - fraction) * arc / np.pi)
        w1 = fraction * np.sinc(fraction * arc / np.pi)
        unit = (w0 * start + w1 * value) / np.sinc(arc / np.pi)
        return OneEuroState(timestamp_ns, value, unit, speed)


def filtered_config(ep, params):
    if params is None:
        return replace(ep.config, landmark_filter="none")
    return replace(
        ep.config,
        landmark_filter="one_euro",
        landmark_filter_min_cutoff_hz=params[0],
        landmark_filter_beta=params[1],
        landmark_filter_derivative_cutoff_hz=params[2],
    )


def geometry_replay(ep, palm, params, method):
    directions = SphericalDirections(*params) if method == "spherical" else None
    filt = HandLandmarkFilter(OneEuroFilter(*params), directions=directions)
    out = np.full_like(palm, np.nan)
    for lo, hi in ep.segments():
        filt.reset()
        for i in range(lo, hi):
            try:
                state = filt.propose(
                    palm[i],
                    ep.calibration,
                    timestamp_ns=int(ep.stamps[i]),
                    sequence_id=int(ep.ids[i]),
                )
                ep.calibration.calibrated_directions(state.landmarks, ep.config.bone_length_tolerance)
                filt.commit(state)
                out[i] = state.landmarks
            except HandGeometryRejected:
                continue
    return out


def replay(ep, palm, params):
    r = HandRetargeter(filtered_config(ep, params), ep.hand)
    r.calibration = ep.calibration
    n = len(ep.points)
    q = np.empty((n, 12))
    tips = np.empty((n, 5, 3))
    geometry = np.full((n, 21, 3), np.nan)
    latency = np.empty(n)
    errors = []
    codes = []
    # Warm the CPU optimizer before timing, then reset the temporal state.
    for _ in range(3):
        r.reset(ep.initial[0], timestamp_ns=int(ep.controls[0]) - ep.period_ns)
        r.propose_target(
            ep.points[0],
            timestamp_ns=int(ep.controls[0]),
            filter_timestamp_ns=int(ep.stamps[0]),
            sequence_id=int(ep.ids[0]),
        )
    for segment, (lo, hi) in enumerate(ep.segments()):
        r.reset(ep.initial[segment], timestamp_ns=int(ep.controls[lo]) - ep.period_ns)
        for i in range(lo, hi):
            control = int(ep.controls[i])
            assert r.reference is not None
            last, committed_ns = r.reference
            begin = perf_counter_ns()
            target, error, candidate = r.propose_target(
                ep.points[i], timestamp_ns=control,
                filter_timestamp_ns=int(ep.stamps[i]), sequence_id=int(ep.ids[i]),
            )
            latency[i] = (perf_counter_ns() - begin) / 1e6
            errors.append(type(error) if error is not None else None)
            codes.append(r.optimizer.last_optimize_result() if target is not None else None)
            if target is not None:
                dt = (control - committed_ns) * 1e-9
                if np.max(np.abs(target - last)) > ep.config.max_joint_speed_rad_s * dt + 1e-8:
                    raise RuntimeError("retarget output exceeds configured speed limit")
                if np.any(target < r.limits[:, 0] - 1e-9) or np.any(target > r.limits[:, 1] + 1e-9):
                    raise RuntimeError("retarget output exceeds configured joint limits")
                geometry[i] = palm[i] if candidate is None else candidate.landmarks
                last = target
                r.commit(target, timestamp_ns=control, filter_state=candidate)
            q[i] = last
            tips[i] = r.fk.forward(last, r.fk.fingertip_frame_ids)[:, :3, 3]
    return {"q": q, "tips": tips, "points": geometry, "latency": latency, "errors": errors, "codes": codes}


def norm(v):
    return np.linalg.norm(v, axis=-1)


def gaps(tips):
    return norm(tips[:, 1:] - tips[:, :1])


def summarize(samples):
    result: dict[str, float | None] = {}
    for name, chunks in samples.items():
        values = np.concatenate([np.asarray(a, dtype=float).ravel() for a in chunks])
        values = values[np.isfinite(values)]
        if not len(values):
            result[name] = None
        elif name.endswith("_max"):
            result[name] = float(np.max(values))
        elif name.endswith(("_p50", "_p95", "_p99")):
            result[name] = float(np.percentile(values, int(name[-2:])))
        elif name.endswith("_rms"):
            result[name] = float(np.sqrt(np.mean(values**2)))
        else:
            result[name] = float(np.mean(values))
    return result


def adjacent_mask(ep, quiet):
    mask = quiet[1:] & quiet[:-1] & (np.diff(ep.ids) > 0)
    mask[ep.starts[1:] - 1] = False
    return mask


def geometry_samples(ep, palm, points, quiet):
    mask = adjacent_mask(ep, quiet)
    bones = np.diff(points[:, FINGER_CHAINS], axis=2)
    lengths = norm(bones)
    unit = bones / lengths[..., None]
    unit0, unit1 = unit[:-1][mask], unit[1:][mask]
    angles = np.arctan2(norm(np.cross(unit0, unit1)), (unit0 * unit1).sum(axis=-1))
    tip = FINGER_CHAINS[:, -1]
    distances = gaps(points[:, tip])
    # Pairwise distance jitter over all ten distinct tip pairs.
    i, j = np.triu_indices(5, k=1)
    pairs = norm(points[:, tip[i]] - points[:, tip[j]])
    return {
        "landmark_mm_rms": 1000 * norm(np.diff(points[:, 1:], axis=0)[mask]),
        "direction_deg_rms": np.rad2deg(angles),
        "bone_error_mm_rms": 1000 * (lengths - ep.calibration.bone_lengths),
        "palm_error_mm_rms": 1000 * (norm(points[:, 5] - points[:, 17]) - ep.calibration.palm_width),
        "mcp_displacement_mm_rms": 1000 * norm(points[:, FINGER_CHAINS[:, 0]] - palm[:, FINGER_CHAINS[:, 0]]),
        "distance_jitter_mm_rms": 1000 * np.diff(pairs, axis=0)[mask],
        "input_gap_error_mm_rms": 1000 * (distances[:, :2] - gaps(palm[:, tip])[:, :2]),
    }


def measurements(ep, palm, quiet, result):
    points, q, tips = (result[k] for k in ("points", "q", "tips"))
    out = geometry_samples(ep, palm, points, quiet)
    mask = adjacent_mask(ep, quiet)
    human = gaps(palm[:, FINGER_CHAINS[:, -1]])
    if ep.clean is not None:
        human = gaps(ep.clean[:, FINGER_CHAINS[:, -1]])
    robot = gaps(tips)
    active = human[:, :2] <= ep.config.pinch_start_m
    out.update(
        thumb_index_mm=robot[:, 0] * 1000,
        thumb_middle_mm=robot[:, 1] * 1000,
        pinch_error_mm_rms=(robot[:, :2] - human[:, :2])[active] * 1000,
        joint_step_rad_rms=np.diff(q, axis=0)[mask],
        fk_tip_jitter_mm_rms=1000 * norm(np.diff(tips, axis=0)[mask]),
        fk_index_jitter_mm_rms=1000 * np.diff(robot[:, 0])[mask],
        accepted=np.array([error is None for error in result["errors"]]),
        geometry_reject=np.array([error is HandGeometryRejected for error in result["errors"]]),
        nlopt_failure=np.array([error is nlopt.RoundoffLimited for error in result["errors"]]),
        nlopt_maxtime=[x == 6 for x in result["codes"] if x is not None],
        budget_exceeded=result["latency"] > ep.period_ns / 1e6,
    )
    for suffix in ("p50", "p95", "p99", "max"):
        out["latency_ms_" + suffix] = result["latency"]
    for order, name in enumerate(("velocity_rad_s", "acceleration_rad_s2", "jerk_rad_s3"), start=1):
        chunks = []
        for lo, hi in ep.segments():
            t = (ep.controls[lo:hi] - ep.controls[lo]) * 1e-9
            deriv = q[lo:hi]
            for _ in range(order):
                deriv = np.diff(deriv, axis=0) / np.diff(t)[:, None]
                t = (t[1:] + t[:-1]) / 2
            chunks.append(deriv)
        out[name + "_rms"] = np.concatenate(chunks)
    return out


def response(ep, result):
    """Four-state transitions scored against the same noiseless FK geometry."""
    robot = gaps(result["tips"])
    human = gaps(ep.clean[:, FINGER_CHAINS[:, -1]])
    pair = 1 if ep.name == "middle_pinch" else 0
    rows = []
    for i in range(24, len(robot), 24):
        initial, goal = human[[i - 1, i], pair]
        delta = goal - initial
        if abs(delta) < 0.005:
            continue
        gap = robot[i : i + 24, pair]
        reached = np.flatnonzero((gap - initial) / delta >= 0.9)
        in_band = np.abs(gap - goal) <= 0.002
        settled = np.flatnonzero(in_band[:-1] & in_band[1:])
        velocity = (
            np.diff(result["q"][i - 1 : i + 24], axis=0)
            / np.diff(ep.controls[i - 1 : i + 24] * 1e-9)[:, None]
        )
        rows.append(
            {
                "target_band_ms": (
                    float((ep.controls[i + settled[0]] - ep.controls[i]) / 1e6) if len(settled) else None
                ),
                "peak_velocity_rad_s": float(np.max(np.abs(velocity))),
                "frame": i,
                "closing": bool(delta < 0),
                "response_ms": (
                    float((ep.controls[i + reached[0]] - ep.controls[i]) / 1e6) if len(reached) else None
                ),
                "overshoot_mm": float(max(0.0, np.max(np.sign(delta) * (gap - goal))) * 1000),
                "plateau_error_mm": float(np.mean(np.abs(gap[-8:] - goal)) * 1000),
                "joint_hold_std_rad": float(np.sqrt(np.mean(result["q"][i + 16 : i + 24].var(axis=0)))),
                "tip_hold_std_mm": float(
                    1000 * np.sqrt(np.mean(result["tips"][i + 16 : i + 24].var(axis=0).sum(axis=1)))
                ),
            }
        )
    return rows


def contact_timing(ep, result):
    """Match recorded aggregate force onsets to nearby FK distance crossings."""
    valid = (ep.tactile_ns > 0) & np.isfinite(ep.contact[:, :2]).all(axis=1)
    observed = np.min(ep.contact[:, :2], axis=1) > 0.10
    geometric = gaps(result["tips"])[:, 0] <= ep.config.pinch_start_m
    offsets = []
    events = 0

    def onsets(signal):
        return 1 + np.flatnonzero(signal[1:] & ~signal[:-1])

    for lo, hi in ep.segments():
        edges = ep.controls[lo + onsets(geometric[lo:hi])]
        indices = lo + onsets(observed[lo:hi])
        for t in ep.tactile_ns[indices[valid[indices] & valid[indices - 1]]]:
            events += 1
            if len(edges):
                j = np.argmin(np.abs(edges - t))
                if abs(edges[j] - t) <= 250_000_000:
                    offsets.append(float((edges[j] - t) / 1e6))
                    edges = np.delete(edges, j)
    def p95(values):
        values = values[np.isfinite(values)]
        return float(np.percentile(values, 95)) if values.size else None

    return {
        "valid_timing_rows": int(valid.sum()),
        "recorded_onsets": events,
        "matched_fk_minus_feedback_ms": offsets,
        "aggregate_norm_p95": p95(ep.contact),
        "max_taxel_norm_p95": p95(ep.dense),
    }
