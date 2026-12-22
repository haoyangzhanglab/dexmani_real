"""后台按设备序号写入原生流，停机后合并控制拍和提交回执。"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from dexmani_real.perception.alignment import HISTORY_SAMPLES
from dexmani_real.storage.episode_manager import EpisodeFiles, submission_failure_path
from dexmani_real.storage.hdf5_writer import RawWriter
from dexmani_real.storage.schema import CollectionSource, camera_metadata
from dexmani_real.utils.io import write_json

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from dexmani_real.geometry.camera import CameraSnapshot

logger = logging.getLogger(__name__)

RECORDER_START_TIMEOUT_S = 10.0
RECORDER_STOP_TIMEOUT_S = 60.0


class RecordingCompletion(NamedTuple):
    raw: dict
    errors: tuple[tuple[str, BaseException], ...]


class EpisodeRecorder:
    def __init__(self, data_dir, *, control_hz: float):
        self.data_dir = Path(data_dir)
        self.files = EpisodeFiles()
        self.collection_source: CollectionSource | None = None
        self.streams: dict = {}
        self.ticks: list = []
        self.commands: list = []
        self.events: list = []
        self._done = threading.Event()
        self._end = None
        self.episode_id = uuid4().hex
        self._truncated_reason: str | None = None
        self.completion: RecordingCompletion | None = None

        self._raw = RawWriter(control_hz=control_hz)
        self.closed = threading.Event()
        self.closed.set()
        self._errors: list[tuple[str, BaseException]] = []
        self._save: bool | None = None
        self._closed_at = 0.0

    def truncate(self, reason: str) -> str:
        """只保留首次导致录制中止的原因。"""
        if self._truncated_reason is None:
            self._truncated_reason = reason
        return self._truncated_reason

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
        hand_enabled: bool,
        hand_warnings=None,
        effective_parameters: Mapping[str, object],
        episode_index: int | None = None,
    ):
        try:
            self.collection_source = collection_source
            raw_streams = dict(streams)
            if camera_snapshot is None:
                raw_streams.pop("camera", None)
                raw_streams.pop("cloud", None)
            self.streams = raw_streams.copy()
            self.warning_ns: list[int] = []
            self.cursor = {
                k: max(1, s.latest_sequence + 1 - (1 if k in ("vr", "cloud") else HISTORY_SAMPLES))
                for k, s in self.streams.items()
            }
            if hand_warnings is not None:
                self.streams["overcurrent"] = hand_warnings
                self.cursor["overcurrent"] = hand_warnings.latest_sequence + 1
            metadata = {
                **(camera_metadata(camera_snapshot) if camera_snapshot is not None else {}),
                "episode_id": self.episode_id,
                "hand_enabled": hand_enabled,
                "task_label": task_label,
                "collection_source": collection_source,
                "effective_parameters": json.dumps(effective_parameters, allow_nan=False),
            }
            staging = self.files.reserve(self.data_dir, episode_index)
            ready = threading.Event()
            thread = threading.Thread(
                target=self._write, args=(staging, metadata, raw_streams, ready), name="episode-writer", daemon=False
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

    def _write(self, staging, metadata, raw_streams, ready: threading.Event) -> None:
        try:
            self._raw.open(staging, metadata, raw_streams)
            ready.set()
            while not self._done.wait(0.01):
                self._drain(self._end or self._sequences())
            if self._save:
                self._drain(self._end or self._sequences())
                if self.warning_ns:
                    from bisect import bisect_right

                    clocks = [int(t["control_ns"]) for t in self.ticks]
                    self.events.extend((t, bisect_right(clocks, t) - 1, "overcurrent") for t in self.warning_ns)
                    self.events.sort()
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

    def _sequences(self):
        return {k: s.latest_sequence for k, s in self.streams.items()}

    def seal(self):
        # 等待操作者决定保存时，不能把下一轮准备阶段的样本写进来。
        self._end = self._sequences()

    def _drain(self, limits):
        for name, last in limits.items():
            stream = self.streams[name]
            while (start := self.cursor[name]) <= last:
                stop = min(last + 1, start + 4) if name == "camera" else last + 1
                rows = stream.read_range(start, stop)
                if name == "overcurrent":
                    self.warning_ns.extend(rows["timestamp_ns"].tolist())
                else:
                    self._raw.append(name, rows)
                self.cursor[name] = stop

    def _wait_closed(self, service) -> list[tuple[str, BaseException]] | None:
        """控制线程可先停机，再取回同一次写盘的结果。"""
        while not self.closed.is_set():
            remaining = self._deadline - time.monotonic()
            if remaining <= 0 or self.closed.wait(remaining if service is None else min(remaining, 0.005)):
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
        reason: str | None,
        submission_failures: Sequence[dict] = (),
        error_stages=(),
        details=None,
        arm_receipts: Mapping[int, dict] | None = None,
        service: Callable[[], bool] | None = None,
    ) -> RecordingCompletion | None:
        """只接纳第一次决定。段间等待可被退出打断，设备关闭后再调用会接着等。"""
        if self.completion is not None:
            return self.completion
        if self._save is None:
            self._deadline = time.monotonic() + RECORDER_STOP_TIMEOUT_S
            self._reason = reason
            self._receipts = dict(arm_receipts or {})
            self._save = save
        self._done.set()
        files = self.files
        errors = self._wait_closed(service)
        if errors is None:
            return None

        rows = self._raw.num_ticks
        staging = files.staging
        if not errors and self._save and rows and staging is not None:
            try:
                write_json(
                    {
                        "episode_id": self.episode_id,
                        "termination_reason": reason,
                        "termination_details": details,
                        "error_stages": error_stages,
                        "submission_failures": submission_failures,
                    },
                    staging / "episode.json",
                )
                files.dispose(save=True)
            except BaseException as exc:  # noqa: BLE001 — 发布中断也要报告实际落盘位置。
                errors.append(("recording_disposition", exc))

        # 只有无法随 Raw 发布的故障才单独保存。丢弃前写入，避免段名被复用。
        failure_path = None
        if files.staging is not None:
            discard = not errors
            if submission_failures:
                try:
                    path = submission_failure_path(files.destination)
                    write_json(
                        {"collection_source": self.collection_source, "events": submission_failures},
                        path,
                        overwrite=False,
                    )
                    failure_path = str(path)
                except Exception as exc:  # noqa: BLE001 — 报告失败也不改变丢弃决定。
                    errors.append(("submission_failure_write", exc))
                    logger.error("未能保存提交故障 %s", submission_failures)
            if discard:
                try:
                    files.dispose(save=False)
                except BaseException as exc:  # noqa: BLE001 — 汇总丢弃失败并保留暂存路径。
                    errors.append(("recording_disposition", exc))

        raw: dict[str, object] = {
            "status": "published" if files.published else "failed" if errors else "not_published",
            "path": files.published.name if files.published else None,
            "staging_path": str(files.staging) if files.staging else None,
            "row_count": rows,
            "recording_truncated_reason": self._truncated_reason,
            "submission_failure_path": failure_path,
        }
        self.completion = RecordingCompletion(raw, tuple(errors))
        if files.published is not None:
            logger.info("Raw 已保存 %s，%d 行", files.published, rows)
        elif files.staging is not None:
            logger.warning("Raw 未发布，暂存于 %s", files.staging)
        elif not errors:
            logger.info("Raw 已丢弃或无有效帧")
        if self._truncated_reason:
            logger.warning("Raw 截断 %s", self._truncated_reason)
        if failure_path:
            logger.warning("提交故障记录 %s", failure_path)
        return self.completion
