from dexmani_real.configs.real import RealConfig
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.errors import FeedbackUnavailable, HomePathRejected, HomeTimeout, OperationCancelled
from dexmani_real.robots.homing import home_robot
from dexmani_real.robots.xarm7_xhand import XArm7XHand
from dexmani_real.ui.audio import play_wav
from dexmani_real.ui.keyboard import Keyboard
from dexmani_real.utils import logger, raise_cleanup_errors, require
from dexmani_real.utils.processes import TerminationCheck

class KeyboardSession:
    runtime: RealConfig
    operation_keys: frozenset[str]
    stop_key = False

    def setup(self, termination_requested: TerminationCheck | None, *, stop_actions=None) -> MotionAuthority:
        require(not hasattr(self, "motion"), "session instances are single-use")
        motion = self.motion = MotionAuthority(termination_requested=termination_requested)
        self.epoch = motion.cancel_epoch

        if stop_actions is None:
            stop_actions = {"q": motion.request_quit}
            if self.stop_key:
                stop_actions["s"] = motion.request_stop

        self.keys = Keyboard(motion, stop_actions=stop_actions, operation_keys=self.operation_keys)
        self.robot = XArm7XHand(
            self.runtime.arm,
            self.runtime.hand,
            self.runtime.environment,
            motion=motion,
            check_services=self.check_services,
            table_config=self.runtime.calibration.table_plane,
        )
        return motion

    def close_devices(self, sensors=None) -> list[tuple[str, BaseException]]:
        errors: list[tuple[str, BaseException]] = []
        motion = self.motion
        motion.cleanup(errors, "shutdown_stop", motion.stop_signal.set)
        motion.cleanup(errors, "robot_close", self.robot.close)
        motion.cleanup(errors, "keyboard_stop", self.keys.stop)
        if sensors:
            motion.cleanup(errors, "sensor_shutdown", sensors.shutdown, motion)
        return errors

    def run(self, termination_requested: TerminationCheck | None = None) -> int:
        motion = self.setup(termination_requested)
        try:
            self.keys.start()
            self.execute()
            self.robot.check_health()
        except OperationCancelled:
            if not self.robot.operation_cancelled(self.epoch):
                raise
        except KeyboardInterrupt:
            motion.request_emergency_stop()
            raise
        finally:
            raise_cleanup_errors("keyboard session", self.close_devices())
        return int(motion.estop_request)

    def check_services(self) -> None:
        self.motion.poll_termination()
        self.keys.check_health()

    def execute(self) -> None:
        raise NotImplementedError

def standby_operation(robot: XArm7XHand, epoch: int, *, audio=None) -> None:
    """回位被拒或超时后，确认设备健康和手部保护状态才能继续待机。"""
    with robot.motion.lock:
        if not robot.motion.operation_current(epoch):
            return
        robot.motion.stop_signal.set()
    if robot.operation_cancelled(epoch):
        return

    try:
        if audio:
            audio.submit(play_wav, "即将回到初始姿态.wav")
        home_robot(robot, cancel_epoch=epoch)
        if audio:
            audio.submit(play_wav, "已经回到初始姿态.wav")
    except (HomePathRejected, FeedbackUnavailable, HomeTimeout) as exc:
        robot.check_health()
        robot.motion.hand_safety.require_ready()
        logger.warning("操作未完成：%s", exc)
    except OperationCancelled:
        if not robot.operation_cancelled(epoch):
            raise
