"""Offline paired xArm7 benchmark. Invoke from the candidate checkout."""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from ik_metrics import compare

HERE = Path(__file__).resolve().parent
BASE = "b83f9a0e190cfb91b53378a30a595ebf118e3be7"


def worker(root, script, *args):
    env = dict(
        os.environ,
        PYTHONPATH=str(root),
        PYTHONNOUSERSITE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    completed = subprocess.run(
        [sys.executable, HERE / script, *map(str, args)],
        cwd=root,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return json.loads(completed.stdout)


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
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("output must be a new or empty directory")
    roots = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "inputs.npz"
    started = datetime.now(timezone.utc).isoformat()
    # One target builder from this checkout, independent of either measured solver.
    builder = HERE.parents[1]
    prepared = worker(builder, "ik_inputs.py", inputs, *(p.resolve() for p in args.raw))
    versions: dict[str, dict] = {}
    run_order = ("baseline", "candidate", "candidate", "baseline")
    for name in run_order:
        run = 2 if name in versions else 1
        version = worker(
            roots[name], "ik_worker.py", inputs, out / f"{name}_{run}.csv.gz"
        )
        if name == "baseline" and version["sha"] != BASE:
            parser.error(f"baseline must be the original {BASE}")
        if name in versions and version != versions[name]:
            raise RuntimeError(f"{name} changed between benchmark runs")
        versions[name] = version
    for key, value in versions["baseline"].items():
        if key != "sha" and versions["candidate"][key] != value:
            raise ValueError(
                f"inconsistent A/B environment or control parameter: {key}"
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
        "started_utc": started,
        "versions": versions,
        **prepared,
        "system": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "blas_threads": 1,
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "run_order": run_order,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    compare(out)
    print(out / "summary.md")


if __name__ == "__main__":
    main()
