"""Offline paired xArm7 benchmark. Invoke from the candidate checkout."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ik_metrics import compare, summarize_sweep

HERE = Path(__file__).resolve().parent
BASE = "b83f9a0e190cfb91b53378a30a595ebf118e3be7"


def worker(root, *args, capture=False):
    env = dict(
        os.environ,
        PYTHONPATH=str(root),
        PYTHONNOUSERSITE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    completed = subprocess.run(
        [sys.executable, HERE / "ik_worker.py", *map(str, args)],
        cwd=root,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return completed.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=HERE.parents[1])
    parser.add_argument(
        "--raw",
        type=Path,
        action="append",
        default=[],
        help="episode or task directory, repeatable",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new or empty output directory"
    )
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("output must be a new or empty directory")
    roots = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    versions = {
        k: json.loads(worker(root, "env", capture=True)) for k, root in roots.items()
    }
    if versions["baseline"]["sha"] != BASE:
        parser.error(f"baseline must be the original {BASE}")
    for key, value in versions["baseline"].items():
        if (
            key not in ("sha", "sigma_threshold", "max_scale")
            and versions["candidate"][key] != value
        ):
            parser.error(f"inconsistent A/B environment or baseline parameter: {key}")
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "inputs.npz"
    raw_args = [arg for path in args.raw for arg in ("--raw", path.resolve())]
    worker(roots["candidate"], "freeze", "--output", inputs, *raw_args)
    with np.load(inputs, allow_pickle=False) as data:
        segments = json.loads(str(data["manifest"]))
        for i, segment in enumerate(segments):
            clock = data[f"{i}_clock_ns"]
            segment["frames"] = len(clock)
            segment["period_s"] = 1 / segment["hz"]
            intervals = np.diff(clock) * 1e-9
            segment["interval_range_s"] = (
                [intervals.min(), intervals.max()] if len(intervals) else []
            )
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").is_file():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "versions": versions,
        "segments": segments,
        "inputs_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "system": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "blas_threads": 1,
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "run_order": ["baseline", "candidate", "candidate", "baseline"],
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    counts = {"baseline": 0, "candidate": 0}
    for name in metadata["run_order"]:
        counts[name] += 1
        worker(
            roots[name],
            "run",
            "--inputs",
            inputs,
            "--output",
            out / f"{name}_{counts[name]}.csv.gz",
        )
    compare(out)
    if args.sweep:
        summarize_sweep(
            out,
            lambda threshold, scale, file: worker(
                roots["candidate"],
                "run",
                "--inputs",
                inputs,
                "--output",
                file,
                "--threshold",
                threshold,
                "--scale",
                scale,
            ),
        )
    print(out / "summary.md")


if __name__ == "__main__":
    main()
