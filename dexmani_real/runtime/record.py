"""将同一控制拍的观测和完整提交配对，管理连续段及录制结果。"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from dexmani_real.storage.async_writer import AsyncEpisodeWriter
from dexmani_real.storage.episode_manager import EpisodeFiles
from dexmani_real.storage.schema import camera_metadata
from dexmani_real.utils.io import write_json
from dexmani_real.utils.log import error_detail

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from dexmani_real.devices.commands import CommandSubmission
    from dexmani_real.geometry.camera import CameraSnapshot
    from dexmani_real.runtime.observation import Observation

logger = logging.getLogger(__name__)

CollectionSource = Literal["teleop", "policy_rollout", "dagger_intervention"]


@dataclass(frozen=True)
class RecordingCompletion:
    raw: dict
    errors: tuple[tuple[str, BaseException], ...]


class EpisodeRecorder:
    """每个 episode 独占一个 writer。控制线程决定连续段边界和最终处置。"""

    def __init__(self, data_dir, *, control_hz: float, tactile_max_age_s: float):
        self.data_dir = Path(data_dir)
        self.writer = AsyncEpisodeWriter(control_hz=control_hz, tactile_max_age_s=tactile_max_age_s)
        self.files = EpisodeFiles()
        self.collection_source: CollectionSource | None = None
        self.pending_segment_start = True
        self.vr_anchors: list[dict] = []
        self._truncated_reason: str | None = None
        self.completion: RecordingCompletion | None = None

    def check_error(self):
        self.writer.check_accepting()

    def mark_gap(self):
        self.pending_segment_start = True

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
            self.writer.start(staging, metadata)
        except BaseException as exc:
            self.writer.record_error("recording_start", exc)
            raise
        self.check_error()

    def append(
        self,
        row: Observation,
        submission: CommandSubmission | None = None,
        *,
        resend: bool = False,
        hand_mapping: str | None = None,
    ) -> str | None:
        """接纳有效观测和已完整提交的目标。队列满时返回截断原因。"""
        if submission is None:
            if self.pending_segment_start:
                self.check_error()
                return None
            kind = "wait"
        else:
            kind = "resend" if resend else "new"
            publish_ns, reply_ns = submission.action_timing
            if publish_ns <= 0 or not row.observation_timestamp_ns <= publish_ns <= reply_ns:
                raise ValueError("Raw action timing requires observation <= arm publication <= hand reply")
        if not self.writer.try_append(row, submission, self.pending_segment_start, kind):
            return self.truncate("recording_queue_full")
        if hand_mapping is not None:
            self.vr_anchors.append({"control_ns": row.control_timestamp_ns, "hand_mapping": hand_mapping})
        self.pending_segment_start = False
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
        request = self.writer.request_finish(save, reason, self._truncated_reason)
        files = self.files
        files.persist_failures(self.collection_source, submission_failures)
        written = self.writer.wait_closed(service)
        if written is None:
            return None

        errors = list(written.errors)
        report_error = None
        if files.report_error is not None:
            path, exc = files.report_error
            errors.append(("submission_failure_write", exc))
            report_error = {**error_detail("submission_failure_write", exc), "path": str(path)}
        # 报告失败时保留要保存的数据，明确的丢弃请求仍生效。
        if not written.errors and files.staging is not None and (not request.save or report_error is None):
            try:
                publish = request.save and written.row_count > 0
                if publish and arm_goal_takes:
                    write_json(arm_goal_takes, files.staging / "arm_goal_takes.json")
                if publish and self.vr_anchors:
                    write_json(self.vr_anchors, files.staging / "vr_anchors.json")
                files.dispose(save=publish)
            except BaseException as exc:  # noqa: BLE001 — 发布中断也要报告实际落盘位置。
                errors.append(("recording_disposition", exc))

        error = errors[0][1] if errors else None
        raw: dict[str, object] = {
            "status": "failed" if errors else "not_published",
            "path": str(files.published) if files.published else None,
            "staging_path": str(files.staging) if files.staging else None,
            "row_count": written.row_count,
            "recording_truncated_reason": request.truncated_reason,
            "error": (str(error) or type(error).__name__) if error is not None else None,
            "submission_failure_path": str(files.failure_report) if files.failure_report else None,
            "submission_persistence_error": report_error,
        }
        if files.published is not None:
            raw.update(status="published", segment_lengths=list(written.segment_lengths))
        self.completion = RecordingCompletion(raw, tuple(errors))

        if files.published is not None:
            logger.info("Raw 已保存 %s，连续段帧数 %s", files.published, raw["segment_lengths"])
        elif error is None:
            logger.info("Raw 已丢弃或无有效帧")
        if error is not None:
            logger.error("Raw 收尾异常 %s，%s", files.staging or files.published or self.data_dir, raw["error"])
        if request.truncated_reason:
            logger.warning("Raw 截断 %s", request.truncated_reason)
        if files.failure_report:
            logger.warning("提交故障记录 %s", files.failure_report)
        return self.completion
