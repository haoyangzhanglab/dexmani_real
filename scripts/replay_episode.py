from dexmani_real.ui.cli import ConfigParser, nonnegative_index, run_session_cli
from dexmani_real.utils import require

def prepare_replay(runtime, options):
    require(runtime.hand.enabled, "replay requires XHand")
    if rows := options["rows"]:
        require(rows[0] < rows[1], "--rows 要求 START < STOP")
    return runtime

if __name__ == "__main__":
    parser = ConfigParser("默认离线审查，--execute 直接启动真机回放")
    parser.mode.add_argument("--execute", action="store_true", help="驱动真机回放")
    parser.add_argument("episode")
    parser.add_argument(
        "--action-key", choices=("action", "action_ee"), default="action",
        help="action 直接回放关节目标（默认），action_ee 按末端位姿逐拍解 IK",
    )

    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--segment", type=nonnegative_index)
    selection.add_argument("--rows", nargs=2, type=nonnegative_index, metavar=("START", "STOP"))

    runtime, options = parser.options(prepare_replay)

    # 配置预览和设备子进程无需加载 Raw 解码器。
    from dexmani_real.experiments.replay import ReplaySession

    execute = options.pop("execute")
    try:
        session = ReplaySession(runtime, **options)
    except ValueError as exc:
        parser.error(str(exc))
    if execute:
        raise SystemExit(run_session_cli(session.run))
