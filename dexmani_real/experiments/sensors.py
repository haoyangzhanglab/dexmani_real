import time
from collections.abc import Callable
from multiprocessing.process import BaseProcess
from dexmani_real.cameras.realsense import open_realsense, resolve_realsense
from dexmani_real.configs.real import CameraConfig
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.observations.spec import ObservationSpec
from dexmani_real.observations.streams import CameraRequest
from dexmani_real.robots.errors import RobotError
from dexmani_real.utils import configure_logging, raise_cleanup_errors, reject_if
from dexmani_real.utils.processes import SPAWN, join_worker, start_worker

def camera_request(record: str | None, spec: ObservationSpec | None) -> CameraRequest | None:
    if record == "rgbd" or (spec and spec.hoi):
        return CameraRequest("images", depth=True)
    if not spec or not spec.needs_camera:
        return None
    if not spec.camera_clock:
        return CameraRequest("snapshot", depth=False)

    # 只读关节的策略也可能需要复现训练时的相机时钟。
    return CameraRequest(
        output="images" if spec.needs_images else "clock",
        depth=spec.needs_depth,
    )

def run_camera(shared, config: CameraConfig, request: CameraRequest, metadata) -> None:
    configure_logging()
    if request.output == "snapshot":
        with metadata:
            metadata.send(resolve_realsense(config))
        return

    frames = shared.camera
    with open_realsense(config, depth=request.depth) as camera:
        with metadata:
            metadata.send(camera.snapshot)

        while shared.is_running.value:
            frame = camera.read(timeout_s=0.3)
            if frame is None:
                continue

            # write 同步复制像素，返回后即可释放 SDK 帧。
            if request.output == "clock":
                frames.write(**frame.timing)
            elif request.depth:
                frames.write(**frame.timing, rgb=frame.rgb, depth=frame.depth)
            else:
                frames.write(**frame.timing, rgb=frame.rgb)
            del frame

class SensorWorkers:
    def __init__(self, channels, check_startup: Callable[[], None]):
        self.channels = channels
        self.check_startup = check_startup
        self.processes: dict[BaseProcess, bool] = {}  # 进程 → 是否为一次性任务

    def start_camera(self, config: CameraConfig, request: CameraRequest, extrinsics) -> CameraSnapshot:
        frames = self.channels.camera
        ready = (lambda: frames.latest_sequence) if frames is not None else None

        reader, writer = SPAWN.Pipe(duplex=False)
        with reader:
            with writer:
                self.start("camera", run_camera, ready, 15, config, request, writer)
            # 必须先关闭父进程的写端，子进程异常退出时 recv 才能收到 EOF。
            camera = reader.recv()
        return extrinsics(camera) if extrinsics else camera

    def start(self, name: str, target, ready, timeout: float, *args) -> None:
        """常驻进程等到 ready 成立。ready 为 None 时等待一次性任务正常退出。"""
        self.check_startup()
        process = SPAWN.Process(name=name, target=target, args=(self.channels, *args))

        # 启动前即归会话管理，中止时先停止机器人，再回收传感器。
        self.processes[process] = ready is None
        start_worker(process)

        deadline_s = time.monotonic() + timeout
        while True:
            self.check_startup()
            reject_if(time.monotonic() >= deadline_s, f"{name} startup timed out", TimeoutError)

            if self._check_exit(process):
                process.join()
                process.close()
                del self.processes[process]
                return
            if ready is not None and ready():
                return
            time.sleep(0.05)

    def _check_exit(self, process: BaseProcess) -> bool:
        exitcode = process.exitcode
        if exitcode is None:
            return False
        if self.processes[process] and exitcode == 0:
            return True
        raise RobotError(f"sensor worker {process.name} exited: exitcode={exitcode}")

    def check(self) -> None:
        for process in self.processes:
            self._check_exit(process)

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
