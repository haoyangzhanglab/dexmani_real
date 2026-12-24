"""后台按设备序号写入原生流，停机后合并控制拍和提交回执。"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict
from uuid import uuid4

from dexmani_real.datasets.raw.files import EpisodeFiles, RecordingCompletion
from dexmani_real.datasets.raw.rgbd import camera_metadata
from dexmani_real.datasets.raw.schema import CollectionSource, RecordedCommand
from dexmani_real.datasets.raw.writer import RawEpisodeWriter
from dexmani_real.observations.alignment import HISTORY_SAMPLES
from dexmani_real.utils.timing import SERVICE_POLL_S

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy as np

    from dexmani_real.actions import ActionRequest
    from dexmani_real.geometry.camera import CameraSnapshot
    from dexmani_real.robots.commands import CommandSubmission, HandHold
    from dexmani_real.robots.xhand.process import XHandProcess

logger = logging.getLogger(__name__)

RECORDER_START_TIMEOUT_S = 10.0
RECORDER_STOP_TIMEOUT_S = 60.0


class RecordingSummary(TypedDict):
    termination_reason: str | None
    termination_details: str | None
    hand_hold: dict | None
    warning_summary: dict | None
    error_stages: list[str]
    submission_failures: list[dict]


class EpisodeRecorder:
    """单轮录制。控制线程保留回执对象，写盘线程在停止后一次性读取最终状态。"""

    def __init__(self, data_dir, *, control_hz: float):
        self.data_dir = Path(data_dir)
        self.files = EpisodeFiles()
        self.collection_source: CollectionSource | None = None
        self.streams: dict = {}
        self._hand: XHandProcess | None = None
        self.ticks: list[np.ndarray] = []
        self.commands: list[RecordedCommand] = []
        self.events: list[tuple[int, int, str]] = []
        self._done = threading.Event()
        self._end_lock = threading.Lock()
        self._end: dict[str, int] | None = None
        self.episode_id = uuid4().hex
        self._truncated_reason: str | None = None
        self.completion: RecordingCompletion | None = None

        self._raw = RawEpisodeWriter(control_hz=control_hz)
        self.closed = threading.Event()
        self.closed.set()
        self._errors: list[tuple[str, BaseException]] = []
        self._save: bool | None = None
        self._closed_at = 0.0

    @property
    def tick_index(self) -> int:
        """控制拍、命令和事件共用 Raw 行号。首拍前记为 -1。"""
        return len(self.ticks) - 1

    def add_event(self, name: str, stamp_ns: int | None = None) -> None:
        timestamp = time.monotonic_ns() if stamp_ns is None else stamp_ns
        self.events.append((timestamp, self.tick_index, name))

    def add_command(self, attempt: CommandSubmission | HandHold, *, request: ActionRequest | None = None) -> None:
        """物理提交前即登记，才能追溯部分成功或未确认的请求。"""
        self.commands.append(RecordedCommand(self.tick_index, attempt, request))

    def truncate(self, reason: str) -> None:
        """只保留首次导致录制中止的原因。"""
        if self._truncated_reason is None:
            self._truncated_reason = reason

    def result(self):
        """只有完成处置才能报告最终行数和发布路径。"""
        if self.completion is not None:
            return self.completion.raw
        return {"status": "pending", "staging_path": str(self.files.staging) if self.files.staging else None}

    def start(
        self,
        *,
        streams,
        task_label: str,
        collection_source: CollectionSource,
        camera_snapshot: CameraSnapshot | None,
        hand: XHandProcess | None,
        effective_parameters: Mapping[str, object],
        episode_index: int | None = None,
    ):
        try:
            self.collection_source = collection_source
            self.streams = {
                k: v for k, v in streams.items() if camera_snapshot is not None or k not in ("camera", "cloud")
            }
            self.cursor = {
                k: max(1, s.latest_sequence + 1 - (1 if k in ("vr", "cloud") else HISTORY_SAMPLES))
                for k, s in self.streams.items()
            }
            if hand is not None:
                self.streams["overcurrent"] = hand.io.warnings
                self.cursor["overcurrent"] = hand.io.warnings.latest_sequence + 1
                effective_parameters = {**effective_parameters, **hand.tactile_metadata}
            metadata = {
                **(camera_metadata(camera_snapshot) if camera_snapshot is not None else {}),
                "episode_id": self.episode_id,
                "hand_enabled": hand is not None,
                "task_label": task_label,
                "collection_source": collection_source,
                "effective_parameters": effective_parameters,
            }
            staging = self.files.reserve(self.data_dir, episode_index)
            ready = threading.Event()
            thread = threading.Thread(
                target=self._write, args=(staging, metadata, ready), name="episode-writer", daemon=False
            )
            self.closed.clear()
            try:
                thread.start()
            except Exception:
                self.closed.set()
                raise
            if not ready.wait(RECORDER_START_TIMEOUT_S):
                raise TimeoutError("recording START timed out")
        except BaseException as exc:
            self._errors.append(("recording_start", exc))
            raise
        self.check_accepting()
        if hand is not None:
            self._hand = hand
            hand.on_hold = self.add_command

    def _write(self, staging, metadata, ready: threading.Event) -> None:
        try:
            self._raw.open(staging, metadata, self.streams)
            ready.set()
            while not self._done.wait(0.01):
                self._drain()
            if self._save and not self._errors:
                self._drain()
                self._raw.finish(
                    self._reason, self.ticks, self.commands, self._receipts, self.events, self._truncated_reason
                )
        except BaseException as exc:  # noqa: BLE001 — 后台故障交给控制线程。
            self._errors.append(("writer", exc))
            ready.set()
        finally:
            try:
                self._raw.close()
            except BaseException as exc:  # noqa: BLE001 — 关闭失败时不得发布。
                self._errors.append(("writer_close", exc))
            self._closed_at = time.monotonic()
            self.closed.set()

    def check_accepting(self) -> None:
        if self._errors:
            raise self._errors[0][1]
        if self._save is not None:
            raise RuntimeError("cannot append after recording finish was requested")

    def _sequences(self, *, freeze=False):
        # 只串行化取上限。复制和写盘不会阻塞封口或设备采样。
        with self._end_lock:
            if self._end is not None:
                return self._end
            limits = {k: s.latest_sequence for k, s in self.streams.items()}
            if freeze:
                self._end = limits
            return limits

    def seal(self) -> dict[str, int]:
        """等待保存决定时，后续采样不能混入本轮。无法确定边界的录制不得发布。"""
        try:
            if self._hand is not None:
                self._hand.on_hold = None
                self._hand = None
            return self._sequences(freeze=True)
        except BaseException as exc:
            self._errors.append(("recording_seal", exc))
            raise

    def _drain(self):
        limits = self._sequences()
        for name, last in limits.items():
            stream = self.streams[name]
            while (start := self.cursor[name]) <= last:
                stop = min(last + 1, start + 4) if name == "camera" else last + 1
                rows = stream.read_range(start, stop)
                self._raw.append(name, rows)
                self.cursor[name] = stop

    def _wait_closed(self, service) -> list[tuple[str, BaseException]] | None:
        """控制线程可先停机，再取回同一次写盘的结果。"""
        while not self.closed.is_set():
            remaining = self._deadline - time.monotonic()
            if remaining <= 0 or self.closed.wait(remaining if service is None else min(remaining, SERVICE_POLL_S)):
                break
            if service is not None and not service():
                return None
        errors = self._errors.copy()
        if not self.closed.is_set() or self._closed_at >= self._deadline:
            errors.append(("recording_stop_wait", TimeoutError("recording writer timed out")))
        return errors

    def finish(
        self,
        *,
        save: bool,
        summary: RecordingSummary,
        arm_receipts: Mapping[int, dict] | None = None,
        service: Callable[[], bool] | None = None,
    ) -> RecordingCompletion | None:
        """只接纳第一次决定。段间等待可被退出打断，设备关闭后再调用会接着等。"""
        if self.completion is not None:
            return self.completion
        if self._save is None:
            self._deadline = time.monotonic() + RECORDER_STOP_TIMEOUT_S
            # HDF5 固定首次封口的原因。等待期间若又出错，episode.json 仍需反映最终结果。
            self._reason = summary["termination_reason"]
            self._receipts = dict(arm_receipts or {})
            self._save = save
        self._done.set()
        errors = self._wait_closed(service)
        if errors is None:
            return None

        self.completion = self.files.finalize(
            save=self._save,
            rows=self._raw.num_ticks,
            collection_source=self.collection_source,
            truncated_reason=self._truncated_reason,
            errors=errors,
            summary={**summary, "episode_id": self.episode_id},
        )
        if self.files.published is not None:
            logger.info("Raw 已保存 %s，%d 行", self.files.published, self._raw.num_ticks)
        elif self.files.staging is not None:
            logger.warning("Raw 未发布，暂存于 %s", self.files.staging)
        elif not errors:
            logger.info("Raw 已丢弃或无有效帧")
        if self._truncated_reason:
            logger.warning("Raw 截断 %s", self._truncated_reason)
        if failure_path := self.completion.raw["submission_failure_path"]:
            logger.warning("提交故障记录 %s", failure_path)
        return self.completion
