"""每条 Raw 使用一个有界队列和一个独占 HDF5、视频编码器的写盘线程。"""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from dexmani_real.storage.hdf5_writer import RawWriter

RECORDER_START_TIMEOUT_S = 10.0
RECORDER_STOP_TIMEOUT_S = 60.0
MAX_PENDING_FRAMES = 16


@dataclass(frozen=True)
class FinishRequest:
    save: bool
    reason: str | None
    deadline: float
    truncated_reason: str | None


@dataclass(frozen=True)
class WriterResult:
    """已写入的行和连续段。超时后只保留当时的快照，不能据此发布文件。"""

    row_count: int
    segment_lengths: tuple[int, ...]
    errors: tuple[tuple[str, BaseException], ...]
    timed_out: bool


class AsyncEpisodeWriter:
    """控制线程只提交帧和一次收尾请求。保存时排空队列，丢弃时直接关闭。"""

    def __init__(self, *, control_hz, tactile_max_age_s):
        self._raw = RawWriter(control_hz=control_hz, tactile_max_age_s=tactile_max_age_s)
        self._queue: deque[tuple] = deque()
        self._condition = threading.Condition()
        self.running = False
        self._closed_at: float | None = None
        self.finish_request: FinishRequest | None = None
        self._errors: list[tuple[str, BaseException]] = []

    def record_error(self, stage: str, error: BaseException) -> None:
        """启动与写盘错误按发生顺序传给控制线程，任一错误都禁止发布。"""
        with self._condition:
            self._errors.append((stage, error))

    def start(self, path: Path, metadata: dict) -> None:
        ready = threading.Event()
        thread = threading.Thread(target=self._run, args=(path, metadata, ready), name="episode-writer", daemon=False)
        self.running = True
        try:
            thread.start()
        except Exception:
            # 中断可能发生在线程启动之后，只有普通启动错误能排除线程仍在运行。
            self.running = False
            raise
        if not ready.wait(RECORDER_START_TIMEOUT_S):
            self.record_error("recording_start_wait", TimeoutError("recording START timed out"))

    def check_accepting(self) -> None:
        if self._errors:
            raise self._errors[0][1]
        if self.finish_request is not None:
            raise RuntimeError("cannot append after recording finish was requested")

    def try_append(self, row, command, segment_start: bool, timing: tuple[int, int]) -> bool:
        with self._condition:
            self.check_accepting()
            if len(self._queue) >= MAX_PENDING_FRAMES:
                return False
            self._queue.append((row, command, segment_start, timing))
            self._condition.notify()
        return True

    def request_finish(self, save: bool, reason: str | None, truncated: str | None) -> FinishRequest:
        # 仅控制线程能发布收尾请求。退出打断等待时，继续使用第一次的决定。
        if self.finish_request is not None:
            return self.finish_request
        request = FinishRequest(save, reason, time.monotonic() + RECORDER_STOP_TIMEOUT_S, truncated)
        with self._condition:
            # 写盘线程取得锁后才能读请求。先唤醒，避免中断重试时留下未通知的请求。
            self._condition.notify()
            self.finish_request = request
        return request

    def wait_closed(self, service: Callable[[], bool] | None) -> WriterResult | None:
        """仅在退出打断等待时返回 None。再次等待仍使用原请求的截止时间。"""
        assert self.finish_request is not None
        deadline = self.finish_request.deadline
        while True:
            with self._condition:
                remaining = deadline - time.monotonic()
                if not self.running or remaining <= 0:
                    # 退出时先关设备，回来取结果可能已经过期。以写盘关闭时刻为准。
                    timed_out = self.running or (self._closed_at is not None and self._closed_at >= deadline)
                    errors = tuple(self._errors)
                    if timed_out:
                        errors += (("recording_stop_wait", TimeoutError("recording writer timed out")),)
                    return WriterResult(self._raw.frame_count, tuple(self._raw.segment_lengths), errors, timed_out)
                interval = remaining if service is None else min(remaining, 0.005)
                if self._condition.wait_for(lambda: not self.running, interval):
                    continue
            if service is not None and not service():
                return None

    def _run(self, path: Path, metadata: dict, ready: threading.Event) -> None:
        try:
            self._raw.open(path, metadata)
            ready.set()
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._queue or self.finish_request is not None)
                    finish = self.finish_request
                    if finish is not None and not finish.save:
                        return
                    if finish is not None and not self._queue:
                        break
                    item = self._queue.popleft()
                self._raw.append_frame(*item)
                del item  # 空闲时不持有已编码的 RGB-D 帧。
            self._raw.finish(finish.reason, recording_truncated_reason=finish.truncated_reason)
        except BaseException as exc:  # noqa: BLE001 — 后台错误由控制线程处理。
            self.record_error("writer", exc)
            ready.set()  # 启动失败无需等待可能仍在阻塞的 close。
        finally:
            try:
                self._raw.close()
            except BaseException as exc:  # noqa: BLE001 — 关闭失败也须转交控制线程。
                self.record_error("writer_close", exc)
            with self._condition:
                self._closed_at = time.monotonic()
                self._queue.clear()
                self.running = False
                self._condition.notify()
