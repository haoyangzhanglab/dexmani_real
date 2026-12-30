import time
from collections.abc import Callable
from dataclasses import replace
from multiprocessing.process import BaseProcess
from dexmani_real.cameras.realsense import run_camera
from dexmani_real.robots.errors import RobotError
from dexmani_real.utils import raise_cleanup_errors, reject_if
from dexmani_real.utils.processes import SPAWN, join_worker, start_worker

class SensorWorkers:
    def __init__(self, channels, check_startup: Callable[[], None]):
        self.channels = channels
        self.check_startup = check_startup
        self.processes: list[BaseProcess] = []

    def start_camera(self, config, extrinsics):
        frames = self.channels.camera
        assert frames is not None

        # 父进程先关闭写端，子进程意外退出时 recv 才能收到 EOF。
        reader, writer = SPAWN.Pipe(duplex=False)
        with reader:
            with writer:
                self.start(
                    "camera", run_camera,
                    lambda: frames.latest_sequence, 15,
                    config, writer,
                )
            camera = reader.recv()
        return replace(camera, T_xarm_base_from_color=extrinsics(camera.serial)) if extrinsics else camera

    def start(self, name, target, ready, timeout, *args):
        self.check_startup()
        process = SPAWN.Process(name=name, target=target, args=(self.channels, *args))
        self.processes.append(process)
        start_worker(process)

        deadline_s = time.monotonic() + timeout
        while True:
            self.check_startup()
            reject_if(time.monotonic() >= deadline_s, f"{name} startup timed out", TimeoutError)
            if ready():
                return
            time.sleep(0.05)

    def check(self) -> None:
        for process in self.processes:
            exitcode = process.exitcode
            reject_if(
                exitcode is not None,
                f"sensor worker {process.name} exited: exitcode={exitcode}",
                RobotError,
            )

    def shutdown(self, motion):
        errors: list[tuple[str, BaseException]] = []
        self.channels.is_running.value = False

        # L515 仅采 RGB 时，SDK stop 实测可达 3.2 秒。
        deadline_s = time.monotonic() + 5

        def close(worker):
            exitcode = join_worker(worker, max(0, deadline_s - time.monotonic()), kill_after=1)
            reject_if(exitcode, f"{worker.name} exit={exitcode}", RobotError)

        for process in self.processes:
            motion.cleanup(errors, process.name, close, process)
        raise_cleanup_errors("worker", errors)
