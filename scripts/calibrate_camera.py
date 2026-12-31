from dexmani_real.ui.cli import ConfigParser, run_session_cli

if __name__ == "__main__":
    runtime, _ = ConfigParser("通过真机点动标定相机外参").options(
        lambda cfg, _: cfg.updated(hand=cfg.hand.updated(enabled=False))
    )

    from dexmani_real.experiments.camera_calibration import CameraCalibrator

    raise SystemExit(run_session_cli(CameraCalibrator(runtime).run))
