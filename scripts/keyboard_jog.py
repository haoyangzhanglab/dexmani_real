from dexmani_real.teleoperators.keyboard import KeyboardTeleoperator
from dexmani_real.ui.cli import ConfigParser, run_session_cli

if __name__ == "__main__":
    cfg, _ = ConfigParser("真机键盘点动与回位").options()
    raise SystemExit(run_session_cli(KeyboardTeleoperator(cfg).run))
