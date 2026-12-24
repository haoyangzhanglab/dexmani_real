from dexmani_real.experiments.session import ExperimentSession
from dexmani_real.ui.cli import run_session_cli, session_parser

if __name__ == "__main__":
    parser = session_parser("真机 VR 示教，关闭录制仍控制真机", source="teleop", modes=("rgbd", "state", "none"))
    with parser.options() as (cfg, opts):
        raise SystemExit(run_session_cli(ExperimentSession(cfg, **opts).run))
