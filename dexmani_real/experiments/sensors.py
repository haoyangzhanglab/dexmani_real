import time
from collections.abc import Callable
from multiprocessing.process import BaseProcess
from typing import Literal
from dexmani_real.cameras.realsense import open_realsense
from dexmani_real.configs.real import CameraConfig
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.observations.spec import ObservationSpec
from dexmani_real.robots.errors import RobotError
from dexmani_real.utils import configure_logging, raise_cleanup_errors, reject_if
from dexmani_real.utils.processes import SPAWN, join_worker, start_worker

def camera_mode(record: str | None, spec: ObservationSpec | None) -> Literal["rgb", "rgbd"] | None:
    if record == "rgbd" or (spec and spec.needs_depth):
        return "rgbd"
    return "rgb" if spec and spec.rgb else None

def run_camera(shared, config: CameraConfig, depth: bool, metadata) -> None:
    configure_logging()
    frames = shared.camera
    with open_realsense(config, depth=depth) as camera:
        with metadata:
            metadata.send(camera.snapshot)

        while shared.is_running.value:
            frame = camera.read(timeout_s=0.3)
            if frame is None:
                continue

            # write 同步复制像素，返回后即可释放 SDK 帧。
            if depth:
                frames.write(**frame.timing, rgb=frame.rgb, depth=frame.depth)
            else:
                frames.write(**frame.timing, rgb=frame.rgb)
            del frame

class SensorWorkers:
    def __init__(self, channels, check_startup: Callable[[], None]):
        self.channels = channels
        self.check_startup = check_startup
        self.processes: list[BaseProcess] = []

    def start_camera(self, config: CameraConfig, *, depth: bool, extrinsics) -> CameraSnapshot:
        reader, writer = SPAWN.Pipe(duplex=False)
        with reader:
            with writer:
                self.start(
                    "camera", run_camera,
                    lambda: self.channels.camera.latest_sequence,
                    15,
                    config, depth, writer,
                )
            # 必须先关闭父进程的写端，子进程异常退出时 recv 才能收到 EOF。
            camera = reader.recv()
        return extrinsics(camera) if extrinsics else camera

    def start(self, name: str, target, ready, timeout: float, *args) -> None:
        self.check_startup()
        process = SPAWN.Process(name=name, target=target, args=(self.channels, *args))

        # 启动前即归会话管理，中止时先停止机器人，再回收传感器。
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
            if (exitcode := process.exitcode) is not None:
                raise RobotError(f"sensor worker {process.name} exited: exitcode={exitcode}")

    def shutdown(self, motion) -> None:
        errors: list[tuple[str, BaseException]] = []
        self.channels.is_running.value = False

        # L515 仅采 RGB 时，SDK stop 实测可达 3.2 秒。
        deadline_s = time.monotonic() + 5

        def close(worker: BaseProcess) -> None:
            name = worker.name
            exitcode = join_worker(worker, max(0, deadline_s - time.monotonic()), kill_after=1)
            worker.close()
            reject_if(exitcode, f"{name} exit={exitcode}", RobotError)

        for process in self.processes:
            motion.cleanup(errors, process.name, close, process)
        self.processes.clear()
        raise_cleanup_errors("worker", errors)
