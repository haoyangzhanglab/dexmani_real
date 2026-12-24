#!/usr/bin/env python3
from dexmani_real.experiments.session import run_policy_session
from dexmani_real.ui.cli import session_parser

if __name__ == "__main__":
    parser = session_parser(
        "真机策略与人工接管，--check 仅离线预检", source="dagger_intervention", modes=("rgbd", "state")
    )
    with parser.options() as (cfg, opts):
        run_policy_session(cfg, **opts)
