from dexmani_real.experiments.replay import ReplaySession
from dexmani_real.ui.cli import ConfigParser, run_session_cli

if __name__ == "__main__":
    parser = ConfigParser("默认离线审查，--execute 直接启动真机回放")
    parser.mode.add_argument("--execute", action="store_true", help="驱动真机回放")
    parser.add_argument("episode")
    parser.add_argument("--segment", type=int)
    parser.add_argument("--rows", nargs=2, type=int, metavar=("START", "STOP"))
    cfg, opts = parser.options()
    execute = opts.pop("execute")
    session = ReplaySession(cfg, **opts)
    if execute:
        raise SystemExit(run_session_cli(session.run))
