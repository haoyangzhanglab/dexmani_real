from typing import Any
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.errors import FeedbackUnavailable, HomePathRejected, HomeTimeout, OperationCancelled
from dexmani_real.robots.homing import home_robot
from dexmani_real.robots.xarm7_xhand import XArm7XHand
from dexmani_real.ui.audio import play_wav
from dexmani_real.ui.keyboard import Keyboard
from dexmani_real.utils import logger, raise_cleanup_errors, require

class KeyboardSession:
    runtime: Any
    operation_keys: frozenset[str]
    stop_key = False

    def setup(self, termination_requested, bindings=None):
        require(not hasattr(self, "motion"), "session instances are single-use")
        motion = self.motion = MotionAuthority(termination_requested=termination_requested)
        self.epoch = motion.cancel_epoch

        if bindings is None:
            bindings = {"q": motion.request_quit}
            if self.stop_key:
                bindings["s"] = motion.request_stop
        self.keys = Keyboard(motion, bindings=bindings, operation_keys=self.operation_keys)
        self.robot = XArm7XHand(
            self.runtime.arm,
            self.runtime.hand,
            self.runtime.environment.eef_bounds_m,
            motion=motion,
            check_services=self.check_services,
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

    def run(self, termination_requested=None) -> int:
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

    def check_services(self):
        self.motion.poll_termination()
        self.keys.check_health()

    def execute(self):
        raise NotImplementedError

def standby_operation(robot, epoch, *, audio=None, tactile=False) -> None:
    with robot.motion.lock:
        if not robot.motion.operation_current(epoch):
            return
        robot.motion.stop_signal.set()
    if robot.operation_cancelled(epoch) or (tactile and not robot.hand_config.enabled):
        return

    try:
        if tactile:
            logger.info("正在校准触觉，请保持五指无接触。可按 S 或 Esc 中断。")
            return robot.calibrate_tactile(cancel_epoch=epoch)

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
