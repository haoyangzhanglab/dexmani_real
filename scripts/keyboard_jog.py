from dexmani_real.ui.cli import ConfigParser, run_session_cli

if __name__ == "__main__":
    runtime, _ = ConfigParser("真机键盘点动与回位").options()

    from dexmani_real.experiments.jog import KeyboardTeleoperator

    raise SystemExit(run_session_cli(KeyboardTeleoperator(runtime).run))
