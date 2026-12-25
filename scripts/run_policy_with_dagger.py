#!/usr/bin/env python3
from dexmani_real.experiments.session import run_experiment

if __name__ == "__main__":
    run_experiment("真机策略与人工接管，--check 仅离线预检", source="dagger_intervention")
