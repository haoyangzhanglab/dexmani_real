from dexmani_real.datasets.raw.actions import row_ranges
from dexmani_real.experiments.replay import ReplaySession, load_replay_trajectory
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.kinematics.robot_model import ARM_DOF
from dexmani_real.ui.cli import ConfigParser, run_session_cli
from dexmani_real.utils import logger


def review_workspace(runtime, trajectory) -> None:
    fk, bounds = XArm7Kinematics(), runtime.environment.eef_bounds
    for label, values in (("提交目标", trajectory.targets), ("同拍实测", trajectory.measured)):
        xyz = fk.forward_batch(values[:, :ARM_DOF])[:, :3, 3]
        outside = ((xyz < bounds[:, 0]) | (xyz > bounds[:, 1])).any(axis=1)
        if outside.any():
            ranges = row_ranges(outside, trajectory.raw_start_row)
            logger.warning("%s · 末端超出名义工作区 · %s", label, ranges)


if __name__ == "__main__":
    parser = ConfigParser("默认离线审查，--execute 直接启动真机回放")
    parser.mode.add_argument("--execute", action="store_true", help="驱动真机回放")
    parser.add_argument("episode")
    parser.add_argument("--segment", type=int)
    parser.add_argument("--rows", nargs=2, type=int, metavar=("START", "STOP"))
    with parser.options() as (cfg, opts):
        episode = opts.pop("episode")
        if opts.pop("execute"):
            raise SystemExit(run_session_cli(ReplaySession(cfg, episode, **opts).run))
        review_workspace(cfg, load_replay_trajectory(episode, cfg, **opts))
