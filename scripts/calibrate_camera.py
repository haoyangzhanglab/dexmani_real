from dexmani_real.experiments.camera_calibration import CameraCalibrator
from dexmani_real.ui.cli import ConfigParser, run_session_cli

if __name__ == "__main__":
    cfg, _ = ConfigParser("通过真机点动标定相机外参").options()
    raise SystemExit(run_session_cli(CameraCalibrator(cfg).run))
