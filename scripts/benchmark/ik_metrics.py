"""Summaries and plots of paired command-space replay, separated by data source."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

BINS = [0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.20, np.inf]
JOINTS = [f"q{i}" for i in range(1, 8)]
JUMP_RAD = np.deg2rad(
    30
)  # Large one-frame branch-switch proxy in unwrapped command space.


def metrics(frame, latency):
    attempted = frame.status.dropna()
    fields = {
        "frames": len(frame),
        "accepted_pct": 100 * frame.accepted.mean(),
        "attempts": len(attempted),
        "converged_pct": 100 * (attempted > 0).mean(),
        "max_nfev_pct": 100 * (attempted == 0).mean(),
        "no_step": int(frame.status.isna().sum()),
        "jump_count": int((frame.step_rad > JUMP_RAD).sum()),
        "regularized_pct": 100 * (frame.scale > 1).mean(),
        "sigma_min": frame.sigma.min(),
        "condition_max": frame.condition.max(),
        "projected_frames": int((frame.projected_mm > 0).sum()),
    }
    for name in (
        "pos_mm",
        "rot_deg",
        "step_rad",
        "vel_rad_s",
        "acc_rad_s2",
        "jerk_rad_s3",
        "sigma",
        "condition",
    ):
        series = frame[name].dropna()
        fields.update(
            {
                name + "_mean": series.mean(),
                name + "_max": series.max(),
                name + "_p95": series.quantile(0.95),
            }
        )
    for p in (50, 95, 99):
        fields[f"latency_p{p}_ms"] = latency.quantile(p / 100)
    return {key: None if pd.isna(value) else value for key, value in fields.items()}


def summarize(frames, latencies):
    rows = []
    for source, subset in frames.groupby("source"):
        for group, block in [("All", subset), *subset.groupby("scenario")]:
            latency = latencies.loc[latencies.source == source]
            if group != "All":
                latency = latency.loc[latency.scenario == group]
            rows.append(
                dict(
                    source=source, scenario=group, **metrics(block, latency.latency_ms)
                )
            )
    return rows


def singularity_bins(frame):
    buckets = pd.cut(frame.sigma, BINS, right=False)
    return (
        frame.groupby(["source", buckets], observed=True)
        .accepted.agg(["size", "mean"])
        .rename(columns={"size": "frames", "mean": "acceptance"})
        .reset_index()
    )


def figure_set(out, versions, times):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = out / "figures"
    figures.mkdir()
    sources = sorted(versions["candidate"].source.unique())
    for file, field, label in (
        ("latency", "latency_ms", "Solve latency (ms)"),
        ("position_error", "pos_mm", "FK position error (mm)"),
        ("rotation_error", "rot_deg", "FK rotation error (deg)"),
        ("joint_velocity", "vel_rad_s", "Maximum joint speed (rad/s)"),
        ("joint_step", "step_rad", "Maximum joint step (rad)"),
    ):
        fig, axes = plt.subplots(
            1,
            len(sources),
            figsize=(5 * len(sources), 3.5),
            squeeze=False,
            layout="constrained",
        )
        for ax, source in zip(axes.flat, sources):
            for name, frame in (times if field == "latency_ms" else versions).items():
                vals = np.sort(frame.loc[frame.source == source, field].dropna())
                ax.step(
                    vals,
                    np.arange(1, len(vals) + 1) / len(vals),
                    where="post",
                    label=name,
                    linestyle="--" if name == "candidate" else "-",
                )
            ax.set(title=source, xlabel=label, ylabel="Empirical cumulative fraction")
            ax.grid(alpha=0.25)
            ax.legend()
        fig.savefig(figures / (file + ".png"), dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(
        1,
        len(sources),
        figsize=(6 * len(sources), 4),
        squeeze=False,
        layout="constrained",
    )
    for ax, source in zip(axes.flat, sources):
        for j, (name, frame) in enumerate(versions.items()):
            data = singularity_bins(frame)
            data = data.loc[data.source == source]
            ax.scatter(
                data.sigma.cat.codes + (j - 0.5) * 0.16,
                100 * data.acceptance,
                label=name,
            )
        labels = [f"{lo:g}–{hi:g}" for lo, hi in itertools.pairwise(BINS)]
        ax.set(
            xticks=range(len(labels)),
            xticklabels=labels,
            ylim=(-2, 105),
            title=source,
            xlabel="Pre-step scaled Jacobian minimum singular value",
            ylabel="Accepted frames (%)",
        )
        ax.tick_params(axis="x", rotation=25)
        ax.legend()
    fig.savefig(figures / "singularity.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(
        7,
        len(sources),
        figsize=(6 * len(sources), 10),
        sharex="col",
        squeeze=False,
        layout="constrained",
    )
    for j, source in enumerate(sources):
        data = versions["baseline"].query("source == @source")
        segment = (
            "enter-exit"
            if source == "Synthetic"
            else data.groupby("segment").size().idxmax()
        )
        for name, frame in versions.items():
            subset = frame.query("segment == @segment and source == @source")
            elapsed = (subset.control_ns - subset.control_ns.iloc[0]) * 1e-9
            for k, joint in enumerate(JOINTS):
                axes[k, j].plot(
                    elapsed,
                    subset[joint],
                    "--" if name == "candidate" else "-",
                    label=name,
                )
                axes[k, j].set_ylabel(joint + " (rad)")
        axes[0, j].set_title(source + " · " + segment, fontsize=9)
        axes[0, j].legend()
        axes[-1, j].set_xlabel("Recorded / synthetic time (s)")
    fig.savefig(figures / "trajectory.png", dpi=150)
    plt.close(fig)


def compare(out: Path):
    versions, times, summaries = {}, {}, {}
    failures, bins = [], []
    for name in ("baseline", "candidate"):
        runs = [pd.read_csv(path) for path in sorted(out.glob(f"{name}_*.csv.gz"))]
        frames = runs[0]
        for repeat in runs[1:]:
            pd.testing.assert_frame_equal(
                frames.drop(columns="latency_ms"),
                repeat.drop(columns="latency_ms"),
                check_exact=True,
            )
        versions[name] = frames
        times[name] = pd.concat(runs, ignore_index=True)
        summaries[name] = summarize(frames, times[name])
        rejected = frames[frames.accepted == 0]
        failures.append(rejected.assign(version=name))
        counts = (
            rejected.groupby(["source", "scenario", "reason"])
            .size()
            .reset_index(name="frames")
        )
        binned = singularity_bins(frames)
        binned["sigma"] = binned.sigma.astype(str)
        bins.append(binned.assign(version=name))
        (out / f"{name}_metrics.json").write_text(
            json.dumps(
                {
                    "groups": summaries[name],
                    "failures": counts.to_dict("records"),
                    "sigma_bins": binned.to_dict("records"),
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    keys = ["source", "scenario", "segment", "frame", "control_ns", "h_s"]
    pd.testing.assert_frame_equal(
        versions["baseline"][keys], versions["candidate"][keys], check_exact=True
    )
    pd.concat(failures).to_csv(out / "failure_cases.csv", index=False)
    pd.concat(bins).to_csv(out / "singularity_bins.csv", index=False)
    base, cand = (
        pd.DataFrame(summaries[name]).set_index(["source", "scenario"])
        for name in versions
    )
    comparison = pd.concat(
        {"baseline": base, "candidate": cand, "difference": cand - base},
        names=["version"],
    ).reset_index()
    comparison.to_csv(out / "comparison.csv", index=False)
    lines = [
        "# xArm7 offline paired IK benchmark",
        "",
        (
            "Position and angle compare FK of the returned or held command with the projected request. "
            "Velocity, acceleration and jerk describe the command sequence. Latencies pool two timed runs per version."
        ),
        "",
        "|Source|Scenario|Version|Frames|Accepted %|Pos mean mm|Rot mean °|Speed p95 rad/s|Jumps|Latency p95 ms|Latency p99 ms|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in (
        comparison.query("version != 'difference'")
        .sort_values(["source", "scenario", "version"])
        .itertuples()
    ):
        lines.append(
            f"|{row.source}|{row.scenario}|{row.version}|{row.frames}|{row.accepted_pct:.3f}|"
            f"{row.pos_mm_mean:.5g}|{row.rot_deg_mean:.5g}|{row.vel_rad_s_p95:.5g}|{row.jump_count}|"
            f"{row.latency_p95_ms:.4f}|{row.latency_p99_ms:.4f}|"
        )
    lines += ["", "## Rejected frames", ""]
    for name, frame in versions.items():
        cases = frame[frame.accepted == 0]
        if cases.empty:
            lines.append(f"- {name} accepted every frame.")
        for (source, reason), block in cases.groupby(["source", "reason"]):
            first = block.iloc[0]
            lines.append(
                f"- {name}, {source}, {reason}: {len(block)} frames. First at {first.segment}, frame {first.frame}."
            )
    lines += ["", "## Largest FK position discrepancies", ""]
    for name, frame in versions.items():
        for source, block in frame.groupby("source"):
            worst = block.loc[block.pos_mm.idxmax()]
            lines.append(
                f"- {name}, {source}, {worst.segment}, frame {worst.frame}: {worst.pos_mm:.3f} mm, "
                f"{worst.rot_deg:.3f} degrees, accepted={worst.accepted}, status={worst.status:g}."
            )
    lines += [
        "",
        (
            "The CSVs contain all frames, per-scenario differences and populated singular-value bins. "
            "Plots show both distributions including rejected frames. See docs/ik_ab_benchmark.md for methods."
        ),
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    figure_set(out, versions, times)


def summarize_sweep(out, run):
    from tempfile import TemporaryDirectory

    rows = []
    with TemporaryDirectory() as temp:
        file = Path(temp) / "frames.csv.gz"
        for threshold in (0.01, 0.02, 0.05, 0.08, 0.10):
            for scale in (1.0, 1.5, 2.0, 3.0, 5.0):
                run(threshold, scale, file)
                frames = pd.read_csv(file)
                for row in summarize(frames, frames):
                    rows.append(dict(threshold=threshold, scale=scale, **row))
                # Separate entry and exit halves, so a net improvement cannot hide lag on exit.
                for segment, block in frames.loc[
                    frames.scenario == "Near-singularity"
                ].groupby("segment"):
                    middle = len(block) // 2
                    for part, phase in (
                        ("outbound", block.iloc[: middle + 1]),
                        ("return", block.iloc[middle + 1 :]),
                    ):
                        rows.append(
                            dict(
                                threshold=threshold,
                                scale=scale,
                                source="Synthetic",
                                scenario=f"{segment}/{part}",
                                **metrics(phase, phase.latency_ms),
                            )
                        )
    pd.DataFrame(rows).to_csv(out / "sweep.csv", index=False)
