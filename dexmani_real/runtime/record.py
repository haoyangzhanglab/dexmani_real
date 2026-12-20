"""每轮独占一个有界队列。控制线程配对观测与提交，写盘线程独占 RawWriter。"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from queue import SimpleQueue
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from dexmani_real.storage.episode_manager import EpisodeFiles, submission_failure_path
from dexmani_real.storage.hdf5_writer import RawWriter
from dexmani_real.storage.schema import CollectionSource, camera_metadata
from dexmani_real.utils.io import write_json

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from dexmani_real.devices.commands import CommandSubmission
    from dexmani_real.geometry.camera import CameraSnapshot
    from dexmani_real.runtime.observation import Observation

logger = logging.getLogger(__name__)

RECORDER_START_TIMEOUT_S = 10.0
RECORDER_STOP_TIMEOUT_S = 60.0
MAX_PENDING_FRAMES = 16


class RecordedFrame(NamedTuple):
    row: Observation
    submission: CommandSubmission | None
    segment_start: bool
    resend: bool
    hand_mapping: str | None


class RecordingCompletion(NamedTuple):
    raw: dict
    errors: tuple[tuple[str, BaseException], ...]


class EpisodeRecorder:
    def __init__(self, data_dir, *, control_hz: float):
        self.data_dir = Path(data_dir)
        self.files = EpisodeFiles()
        self.collection_source: CollectionSource | None = None
        self.pending_segment_start = True
        self.episode_id = uuid4().hex
        self._truncated_reason: str | None = None
        self.completion: RecordingCompletion | None = None

        self._raw = RawWriter(control_hz=control_hz)
        self._frames: SimpleQueue[RecordedFrame | None] = SimpleQueue()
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
        task_label: str,
        collection_source: CollectionSource,
        camera_snapshot: CameraSnapshot | None,
        hand_enabled: bool,
        effective_parameters: Mapping[str, object],
        episode_index: int | None = None,
    ):
        try:
            self.collection_source = collection_source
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

    def _write(self, staging, metadata, ready: threading.Event) -> None:
        try:
            self._raw.open(staging, metadata)
            ready.set()
            while self._save is not False and (frame := self._frames.get()) is not None:
                self._raw.append_frame(*frame)
                del frame
            if self._save:
                self._raw.finish(self._reason, takes=self._takes, recording_truncated_reason=self._truncated_reason)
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

    def append(
        self,
        row: Observation,
        submission: CommandSubmission | None = None,
        *,
        resend: bool = False,
        hand_mapping: str | None = None,
    ) -> str | None:
        """接纳有效观测和已完整提交的目标。队列满时返回截断原因。"""
        if submission is not None:
            published, _ = submission.action_timing
            if published < row.observation_timestamp_ns:
                raise ValueError("Raw observation must precede arm publication")
        self.check_accepting()
        if submission is None and self.pending_segment_start:
            return None
        # 控制线程是唯一生产者，检查后队长只可能减小。结束标记不占帧额度。
        if self._frames.qsize() >= MAX_PENDING_FRAMES:
            return self.truncate("recording_queue_full")
        self._frames.put(RecordedFrame(row, submission, self.pending_segment_start, resend, hand_mapping))
        self.pending_segment_start = False
        return None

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
        arm_goal_takes: Mapping[int, int] | None = None,
        service: Callable[[], bool] | None = None,
    ) -> RecordingCompletion | None:
        """只接纳第一次决定。段间等待可被退出打断，设备关闭后再调用会接着等。"""
        if self.completion is not None:
            return self.completion
        if self._save is None:
            self._deadline = time.monotonic() + RECORDER_STOP_TIMEOUT_S
            self._reason = reason
            self._takes = dict(arm_goal_takes or {})
            self._save = save
        # Ctrl-C 可能落在锁存决定与入队之间。重入时重发结束标记，写线程遇首个标记即退出。
        self._frames.put(None)
        files = self.files
        errors = self._wait_closed(service)
        if errors is None:
            return None

        rows = self._raw.frame_count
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
