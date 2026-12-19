"""每轮独占一个有界队列。控制线程配对观测与提交，写盘线程独占 RawWriter。"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from dexmani_real.storage.episode_manager import EpisodeFiles
from dexmani_real.storage.hdf5_writer import RawWriter
from dexmani_real.storage.schema import camera_metadata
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
CollectionSource = Literal["teleop", "policy_rollout", "dagger_intervention"]


class RecordingCompletion(NamedTuple):
    raw: dict
    errors: tuple[tuple[str, BaseException], ...]


class EpisodeRecorder:
    def __init__(self, data_dir, *, control_hz: float, tactile_max_age_s: float):
        self.data_dir = Path(data_dir)
        self.files = EpisodeFiles()
        self.collection_source: CollectionSource | None = None
        self.pending_segment_start = True
        self.vr_anchors: list[dict] = []
        self._truncated_reason: str | None = None
        self.completion: RecordingCompletion | None = None

        self._raw = RawWriter(control_hz=control_hz, tactile_max_age_s=tactile_max_age_s)
        self._frames: deque[tuple[Observation, CommandSubmission | None, bool, bool]] = deque()
        self._condition = threading.Condition()
        self._errors: list[tuple[str, BaseException]] = []
        self._save: bool | None = None
        self._closed_at = 0.0
        self.running = False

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
        camera_snapshot: CameraSnapshot,
        effective_parameters: Mapping[str, object],
        episode_index: int | None = None,
    ):
        try:
            self.collection_source = collection_source
            metadata = {
                **camera_metadata(camera_snapshot),
                "task_label": task_label,
                "collection_source": collection_source,
                "effective_parameters": json.dumps(effective_parameters, allow_nan=False),
            }
            staging = self.files.reserve(self.data_dir, episode_index)
            ready = threading.Event()
            thread = threading.Thread(
                target=self._write, args=(staging, metadata, ready), name="episode-writer", daemon=False
            )
            self.running = True
            try:
                thread.start()
            except Exception:
                self.running = False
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
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._frames or self._save is not None)
                    if self._save is False:
                        return
                    if not self._frames:
                        break
                    row, submission, start, resend = self._frames.popleft()
                self._raw.append_frame(row, submission, segment_start=start, resend=resend)
                del row, submission
            self._raw.finish(self._reason, recording_truncated_reason=self._truncated_reason)
        except BaseException as exc:  # noqa: BLE001 — 后台故障交给控制线程。
            self._errors.append(("writer", exc))
            ready.set()
        finally:
            try:
                self._raw.close()
            except BaseException as exc:  # noqa: BLE001 — 关闭失败时不得发布。
                self._errors.append(("writer_close", exc))
            with self._condition:
                self._frames.clear()
                self._closed_at = time.monotonic()
                self.running = False
                self._condition.notify()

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
            published, reply = submission.action_timing
            if published <= 0 or not row.observation_timestamp_ns <= published <= reply:
                raise ValueError("Raw action timing requires observation <= arm publication <= hand reply")
        start = self.pending_segment_start
        with self._condition:
            self.check_accepting()
            if submission is None and start:
                return None
            if len(self._frames) >= MAX_PENDING_FRAMES:
                return self.truncate("recording_queue_full")
            self._frames.append((row, submission, start, resend))
            self._condition.notify()
        if hand_mapping is not None:
            self.vr_anchors.append({"control_ns": row.control_timestamp_ns, "hand_mapping": hand_mapping})
        self.pending_segment_start = False
        return None

    def _wait_closed(self, service) -> list[tuple[str, BaseException]] | None:
        """控制线程可先停机，再取回同一次写盘的结果。"""
        while True:
            with self._condition:
                remaining = self._deadline - time.monotonic()
                if not self.running or remaining <= 0:
                    errors = self._errors.copy()
                    # 退出期间可能先停设备，按写盘的实际关闭时间判断超时。
                    if self.running or self._closed_at >= self._deadline:
                        errors.append(("recording_stop_wait", TimeoutError("recording writer timed out")))
                    return errors
                interval = remaining if service is None else min(remaining, 0.005)
                if self._condition.wait_for(lambda: not self.running, interval):
                    continue
            if service is not None and not service():
                return None

    def finish(
        self,
        *,
        save: bool,
        reason: str | None,
        submission_failures: Sequence[dict] = (),
        arm_goal_takes: Mapping[int, int] | None = None,
        service: Callable[[], bool] | None = None,
    ) -> RecordingCompletion | None:
        """只接纳第一次决定。段间等待可被退出打断，设备关闭后再调用会接着等。"""
        if self.completion is not None:
            return self.completion
        if self._save is None:
            with self._condition:
                self._deadline = time.monotonic() + RECORDER_STOP_TIMEOUT_S
                self._reason = reason
                # 唤醒后仍须等本线程放锁。先通知，避免中断后留下没有唤醒的请求。
                self._condition.notify()
                self._save = save
        files = self.files
        files.persist_failures(self.collection_source, submission_failures)
        errors = self._wait_closed(service)
        if errors is None:
            return None

        rows = self._raw.frame_count
        staging = files.staging
        # 写盘故障保留暂存目录。仅故障报告写入失败时，明确的丢弃请求仍生效。
        can_dispose = not errors and (not self._save or files.report_error is None)
        if files.report_error is not None:
            errors.append(("submission_failure_write", files.report_error))
        if can_dispose and staging is not None:
            try:
                publish = self._save and rows > 0
                if publish and arm_goal_takes:
                    write_json(arm_goal_takes, staging / "arm_goal_takes.json")
                if publish and self.vr_anchors:
                    write_json(self.vr_anchors, staging / "vr_anchors.json")
                files.dispose(save=publish)
            except BaseException as exc:  # noqa: BLE001 — 发布中断也要报告实际落盘位置。
                errors.append(("recording_disposition", exc))

        raw: dict[str, object] = {
            "status": "failed" if errors else "not_published",
            "path": files.published.name if files.published else None,
            "staging_path": str(files.staging) if files.staging else None,
            "row_count": rows,
            "recording_truncated_reason": self._truncated_reason,
            "submission_failure_path": str(files.failure_report) if files.failure_report else None,
        }
        if files.published is not None:
            raw.update(status="published", segment_lengths=self._raw.segment_lengths)
        self.completion = RecordingCompletion(raw, tuple(errors))

        if files.published is not None:
            logger.info("Raw 已保存 %s，连续段帧数 %s", files.published, raw["segment_lengths"])
        elif files.staging is not None:
            logger.warning("Raw 未发布，暂存于 %s", files.staging)
        elif not errors:
            logger.info("Raw 已丢弃或无有效帧")
        if self._truncated_reason:
            logger.warning("Raw 截断 %s", self._truncated_reason)
        if files.failure_report:
            logger.warning("提交故障记录 %s", files.failure_report)
        return self.completion
