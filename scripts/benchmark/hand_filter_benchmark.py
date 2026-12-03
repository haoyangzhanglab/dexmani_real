"""Offline paired hand-filter experiments. Run from the repository root with python -m."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np

from dexmani_real.data.raw import discover_episode_dirs
from dexmani_real.robot.model import (
    XARM7_XHAND_RIGHT_URDF_PATH,
    XHAND_RIGHT_URDF_PATH,
    XHAND_SDK_JOINT_NAMES,
)

from .hand_filter_inputs import palm_stream, quiet_frames, read_episode, synthetic
from .hand_filter_metrics import (
    contact_timing,
    gaps,
    geometry_replay,
    geometry_samples,
    measurements,
    replay,
    response,
    summarize,
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def scalar_metrics(data):
    return summarize({k: [v] for k, v in data.items()})


def select_parameters(training, out):
    grid = list(product((0.5, 0.8, 1.0, 1.5, 2.0), (0.0, 0.02, 0.05, 0.10, 0.20), (0.5, 1.0, 2.0)))
    rows = []

    def screen(params, method):
        scores = []
        for ep, palm, quiet in training:
            points = geometry_replay(ep, palm, params, method)
            m = scalar_metrics(geometry_samples(ep, palm, points, quiet))
            rejected = np.mean(~np.isfinite(points[:, 0, 0]))
            # One millimeter of plateau motion vs five mm of instantaneous pinch lag.
            if m["landmark_mm_rms"] is None or m["input_gap_error_mm_rms"] is None:
                raise ValueError(f"{ep.name}: selection needs quiet intervals and valid geometry")
            score = m["landmark_mm_rms"] + m["input_gap_error_mm_rms"] / 5 + 100 * rejected
            scores.append(score)
            rows.append(
                dict(
                    stage="geometry",
                    method=method,
                    episode=ep.name,
                    min_hz=params[0],
                    beta=params[1],
                    derivative_hz=params[2],
                    score=score,
                    **m,
                )
            )
        return np.mean(scores)

    ranking = sorted((screen(p, "component"), p) for p in grid)
    initial = (1.0, 0.05, 1.0)
    short = list(dict.fromkeys([p for _, p in ranking[:3]] + [initial]))
    # Compare the two direction models at identical bandwidths on both real
    # selection episodes. Only the reviewed production model goes to validation.
    for p in short:
        screen(p, "spherical")
    finalists = []
    for p in short:
        scores = []
        for ep, palm, quiet in training:
            m = scalar_metrics(measurements(ep, palm, quiet, replay(ep, palm, p)))
            if m["pinch_error_mm_rms"] is None:
                raise ValueError(f"{ep.name}: selection needs active pinch samples")
            score = (
                100 * (1 - m["accepted"])
                + m["landmark_mm_rms"]
                + m["pinch_error_mm_rms"] / 5
                + m["joint_step_rad_rms"] / 0.02
                + m["input_gap_error_mm_rms"] / 5
                + 100 * m["budget_exceeded"]
            )
            scores.append(score)
            rows.append(
                dict(
                    stage="retarget",
                    method="component",
                    episode=ep.name,
                    min_hz=p[0],
                    beta=p[1],
                    derivative_hz=p[2],
                    score=score,
                    **m,
                )
            )
        finalists.append((np.mean(scores), p))
    write_csv(out / "parameter_sweep.csv", rows)
    return min(finalists)[1]


def describe(ep, palm, quiet):
    dt = np.concatenate([np.diff(ep.stamps[a:b]) for a, b in ep.segments()])
    ds = np.concatenate([np.diff(ep.ids[a:b]) for a, b in ep.segments()])
    hist = {str(s): int(np.sum(ds == s)) for s in np.unique(ds)}
    return {
        "source": ep.source,
        "split": ep.split,
        "rows": len(palm),
        "segment_starts": ep.starts.tolist(),
        "quiet_frames": int(quiet.sum()),
        "valid_fraction": float(np.isfinite(palm[:, 0, 0]).mean()),
        "recv_interval_ms_min_p50_p95_p99_max": np.percentile(dt / 1e6, [0, 50, 95, 99, 100]).tolist(),
        "sequence_delta_histogram": hist,
        "unrecorded_packets_within_segments": int(np.maximum(0, ds - 1).sum()),
        "optical_packet_loss": None,
        "config": asdict(ep.config),
        "period_ns": ep.period_ns,
        "lower_rad": list(ep.hand.qpos_min_rad),
        "upper_rad": list(ep.hand.qpos_max_rad),
        "palm_width_m": ep.calibration.palm_width,
        "bone_lengths_m": ep.calibration.bone_lengths.tolist(),
    }


def plot(out, groups, pulse):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = out / "figures"
    folder.mkdir()
    metrics = {
        "landmark_jitter": ("landmark_mm_rms", "Quiet landmark step RMS (mm)"),
        "bone_length_error": ("bone_error_mm_rms", "Phalanx length error RMS (mm)"),
        "fingertip_distance": ("distance_jitter_mm_rms", "Quiet tip-pair step RMS (mm)"),
        "joint_velocity": ("velocity_rad_s_rms", "Joint velocity RMS (rad/s)"),
        "latency": ("latency_ms_p95", "P95 retarget latency (ms)"),
        "grasp_comparison": ("pinch_error_mm_rms", "Active pinch error RMS (mm)"),
    }
    for filename, (key, title) in metrics.items():
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for j, mode in enumerate(("none", "one_euro")):
            categories = ["Raw/selection", "Raw/validation", "Synthetic/challenge"]
            ax.bar(
                np.arange(3) + (j - 0.5) * 0.34,
                [groups[mode][src][key] for src in categories],
                width=0.34,
                label=mode,
            )
        ax.set(
            xticks=np.arange(3), xticklabels=["Raw selection", "Raw validation", "Synthetic"], ylabel=title
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / f"{filename}.png", dpi=140)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for mode, curve in pulse.items():
        ax.plot(curve[0], curve[1], label=mode)
    ax.set(xlabel="Synthetic time (s)", ylabel="Thumb–index distance (mm)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "pinch_response.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--selection", type=Path, action="append", required=True)
    parser.add_argument("--validation", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    datasets = []
    seen = set()
    for split, roots in [("selection", args.selection), ("validation", args.validation)]:
        for root in roots:
            for path in discover_episode_dirs(root):
                if path.resolve() in seen:
                    raise ValueError(f"episode reused across inputs: {path.name}")
                seen.add(path.resolve())
                datasets.append(read_episode(path, split))
    datasets.extend(synthetic())
    records = []
    for ep in datasets:
        palm = palm_stream(ep)
        records.append((ep, palm, quiet_frames(ep, palm)))
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    train = [record for record in records if record[0].split == "selection"]
    params = select_parameters(train, out)
    print(f"Selected {params}", flush=True)
    sources = [
        *Path("scripts/benchmark").glob("hand_filter*.py"),
        *Path("dexmani_real/teleop/retargeting").glob("*.py"),
    ]
    meta = {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "versions": {k: version(k) for k in ("numpy", "scipy", "nlopt", "dex-retargeting", "pin", "torch")},
        "urdf_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (XARM7_XHAND_RIGHT_URDF_PATH, XHAND_RIGHT_URDF_PATH)
        },
        "joint_order": list(XHAND_SDK_JOINT_NAMES),
        "params": params,
        "timing_order": ["none", "one_euro", "one_euro", "none"],
        "initial_state": "Raw first measured joints; subsequent segments use preceding submitted target",
        "filter_clock": "host landmark packet receive time",
        "solver_clock": "recorded control time",
        "synthetic_seed_base": 9137,
        "synthetic_noise_std_m": 0.00045,
        "episodes": {ep.name: describe(ep, p, q) for ep, p, q in records},
    }
    write_json(out / "metadata.json", meta)
    buckets = {mode: defaultdict(lambda: defaultdict(list)) for mode in ("none", "one_euro")}
    summaries = {}
    responses = {}
    tactile = {}
    pulse = {}
    physical = {}
    for pass_id, mode in enumerate(("none", "one_euro", "one_euro", "none")):
        bandwidth = params if mode == "one_euro" else None
        groups = buckets[mode]
        responses.setdefault(mode, {})
        tactile.setdefault(mode, {})
        for ep, palm, quiet in records:
            result = replay(ep, palm, bandwidth)
            if pass_id < 2:
                data = measurements(ep, palm, quiet, result)
            else:
                data = {"latency_ms_" + suffix: result["latency"] for suffix in ("p50", "p95", "p99", "max")}
                data["budget_exceeded"] = result["latency"] > ep.period_ns / 1e6
            for key in (ep.source, ep.source + "/" + ep.split, ep.source + "/" + ep.name):
                for k, v in data.items():
                    groups[key][k].append(v)
            if pass_id >= 2:
                continue
            if ep.source == "Synthetic":
                responses[mode][ep.name] = response(ep, result)
                if ep.name == "index_pinch":
                    t = (ep.controls - ep.controls[0]) * 1e-9
                    pulse[mode] = (t, 1000 * gaps(result["tips"])[:, 0])
                    pulse["clean input"] = (t, 1000 * gaps(ep.clean[:, [4, 8, 12, 16, 20]])[:, 0])
                    physical[mode] = result["q"]
                    physical["seconds"] = t
                    # Translate the synthetic wrist origin back to the URDF root.
                    physical["center"] = ep.clean[24, [4, 8]].mean(axis=0) + [0.0065, 0.004, 0]
            elif ep.contact is not None:
                tactile[mode][ep.name] = contact_timing(ep, result)
    for mode, groups in buckets.items():
        summaries[mode] = {key: summarize(samples) for key, samples in groups.items()}
        write_json(
            out / ("baseline_metrics.json" if mode == "none" else "candidate_metrics.json"), summaries[mode]
        )
    write_json(out / "responses.json", responses)
    write_json(out / "recorded_tactile.json", tactile)
    np.savez(out / "synthetic_physics_inputs.npz", **physical)
    rows = []
    for group, metrics in summaries["none"].items():
        for k, a in metrics.items():
            b = summaries["one_euro"][group][k]
            rows.append(
                {
                    "group": group,
                    "metric": k,
                    "none": a,
                    "one_euro": b,
                    "difference": None if a is None or b is None else b - a,
                }
            )
    write_csv(out / "comparison.csv", rows)
    plot(out, summaries, pulse)

    def fmt(x):
        return "N/A" if x is None else f"{x:.5g}"

    lines = [
        "# Hand filter benchmark",
        "",
        f"Candidate (min Hz, beta, derivative Hz) = {params}.",
        "",
        "| Cohort | Metric | none | one_euro | Difference |",
        "|---|---|---:|---:|---:|",
    ]
    lines += [
        "| "
        + " | ".join([r["group"], r["metric"], *(fmt(r[k]) for k in ("none", "one_euro", "difference"))])
        + " |"
        for r in rows
        if r["group"] in ("Raw", "Raw/validation", "Synthetic")
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
