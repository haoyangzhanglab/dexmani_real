from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from dexmani_real.data.raw import camera_metadata
from dexmani_real.data.raw_writer import RawWriter
from dexmani_real.utils.io import publish, write_json
from dexmani_real.utils.log import error_detail

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from dexmani_real.geometry.camera import CameraSnapshot
    from dexmani_real.robot.commands import CommandSubmission, RobotCommand
    from dexmani_real.robot.xhand.process import XHandProcess
    from dexmani_real.runtime.observation import Observation

CollectionSource = Literal["teleop", "policy_rollout", "dagger_intervention"]

logger = logging.getLogger(__name__)
RECORDER_START_TIMEOUT_S = 10.0
RECORDER_STOP_TIMEOUT_S = 60.0
MAX_PENDING_FRAMES = 16


def format_recording_result(raw: dict | None) -> tuple[int, str]:
    """展示 Recorder 的观察结果；不判断设备停止或是否允许开始新段。"""
    if raw is None:
        return logging.INFO, "Raw：未启用或尚未开始录制。"
    status = raw["status"]
    level, description = {
        "published": (logging.INFO, "Raw 保存成功，已发布"),
        "failed": (logging.ERROR, "Raw 录制失败，未发布有效 Episode"),
        "not_published": (logging.INFO, "Raw 未发布"),
        "pending": (logging.WARNING, "仍在收尾，尚无最终录制结果"),
    }[status]
    truncated = raw["recording_truncated_reason"]
    if status == "published":
        if raw["error"] is not None:
            level, description = logging.ERROR, "Raw 已发布，收尾发生异常"
        elif truncated is not None:
            level, description = logging.WARNING, "部分数据已保存，录制发生截断"
    lines = [f"Raw：{status}（{description}）。",
             f"Recorded rows{' (当前)' if status == 'pending' else ''}: {raw['row_count']}"]
    if raw["path"] is not None:
        lines.append(f"Path: {raw['path']}")
    if truncated is not None:
        lines.append(f"录制截断原因：{truncated}")
    if raw["error"] is not None:
        lines.append(f"录制错误：{raw['error']}")
    xhand_crc = raw["xhand_crc_counts"]
    if any(xhand_crc.values()):
        lines.append(f"XHand CRC: {xhand_crc}")
    if raw["staging_path"] is not None:
        lines.append(f"Staging：{raw['staging_path']}")
    if raw["submission_failure_path"] is not None:
        lines.append(f"Submission failures: {raw['submission_failure_path']}")
    if raw["submission_persistence_error"] is not None:
        level = logging.ERROR
        lines.append(f"Submission failure record: {raw['submission_persistence_error']}")
    return level, "\n".join(lines)


@dataclass(frozen=True)
class _FinishRequest:
    save: bool
    reason: str | None
    deadline: float
    xhand_crc_counts: dict[str, int]


@dataclass(frozen=True)
class RecordingCompletion:
    save: bool
    reason: str | None
    raw: dict
    error: BaseException | None
    timed_out: bool
    secondary_errors: tuple[tuple[str, BaseException], ...] = ()


class EpisodeRecorder:
    """每个 episode 独占一个 writer。控制线程决定连续段边界和最终处置。"""

    def __init__(self, data_dir, *, control_hz, hand: XHandProcess):
        self.data_dir = Path(data_dir)
        self.writer = RawWriter(control_hz=control_hz)
        self._pending: deque[tuple[Observation, RobotCommand | None, bool, tuple[int, int]]] = deque()
        self._condition = threading.Condition()
        self.writer_pending = False
        self.error: BaseException | None = None
        self._secondary_errors: list[tuple[str, BaseException]] = []
        self.recording_truncated_reason: str | None = None
        self.pending_segment_start = True
        self.finish_request: _FinishRequest | None = None
        self.completion: RecordingCompletion | None = None
        self.staging_path: Path | None = None
        self.published_path: Path | None = None
        self.hand = hand
        self.submission_failures: list[dict] = []
        self.submission_failure_path: Path | None = None
        self.submission_persistence_error: dict | None = None
        self.collection_source: CollectionSource | None = None
        self.initial_xhand_crc: dict[str, int] = {}

    def _record_error(self, stage: str, error: BaseException) -> None:
        with self._condition:
            if self.error is None:
                self.error = error
            else:
                self._secondary_errors.append((stage, error))

    def check_error(self):
        if self.error is not None:
            raise self.error

    def mark_gap(self):
        if not self.pending_segment_start:
            self.pending_segment_start = True
            logger.info("录制间断；下一行开始新的连续区间。")

    def result(self):
        """返回已缓存的终态，或未处置文件时的观测快照。"""
        if self.completion is not None:
            return self.completion.raw
        error = self.error
        pending = self.writer_pending or (self.staging_path is not None and error is None)
        return self._snapshot(error, pending=pending)

    def _snapshot(self, error, *, pending=False):
        # 超时是最终失败，即使后台 writer 仍未退出。
        if self.published_path is not None:
            status = "published"
        elif pending:
            status = "pending"
        else:
            status = "failed" if error is not None else "not_published"
        return {
            "status": status,
            "submission_failure_path": str(self.submission_failure_path) if self.submission_failure_path else None,
            "submission_persistence_error": self.submission_persistence_error,
            **({"submission_failures": self.submission_failures.copy()}
               if self.submission_failures and self.submission_failure_path is None else {}),
            "path": str(self.published_path) if self.published_path is not None else None,
            "staging_path": str(self.staging_path) if self.staging_path is not None else None,
            "row_count": self.writer.frame_count,
            "error": (str(error) or type(error).__name__) if error is not None else None,
            "recording_truncated_reason": self.recording_truncated_reason,
            "xhand_crc_counts": self.finish_request.xhand_crc_counts if self.finish_request else {},
        }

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
            self.initial_xhand_crc = self.hand.crc_counts
            metadata = {
                **camera_metadata(camera_snapshot),
                "task_label": task_label,
                "collection_source": collection_source,
                "effective_parameters": json.dumps({
                    **effective_parameters,
                    "tactile_reset": self.hand.tactile_reset_metadata,
                    "tactile_calibration": self.hand.tactile_calibration_metadata,
                }, allow_nan=False),
            }
            self.data_dir.mkdir(parents=True, exist_ok=True)
            name = (
                f"episode_{time.strftime('%Y%m%d_%H%M%S')}"
                if episode_index is None else f"episode_{episode_index:03d}"
            )
            suffix = 0
            while True:
                candidate = name if suffix == 0 else f"{name}_{suffix}"
                destination, staging = (
                    self.data_dir / candidate,
                    self.data_dir / f".tmp_{candidate}",
                )
                sidecar = self.data_dir / f"{candidate}.submission-failures.json"
                try:
                    staging.mkdir(exist_ok=False)
                except FileExistsError:
                    pass
                else:
                    # 持有暂存目录期间，Raw 与故障记录共用同一个段名。
                    if not os.path.lexists(destination) and not os.path.lexists(sidecar):
                        break
                    staging.rmdir()
                if episode_index is not None:
                    raise FileExistsError(f"explicit episode name already exists: {destination}")
                suffix += 1
            self.staging_path = staging
            ready = threading.Event()
            thread = threading.Thread(
                target=self._write_episode,
                args=(staging, metadata, ready),
                name="episode-writer",
                daemon=False,
            )
            self.writer_pending = True
            try:
                thread.start()
            except Exception:
                # KeyboardInterrupt 可能发生在线程启动后，仍须等 writer 自己报告完成。
                self.writer_pending = False
                raise
        except BaseException as exc:
            self._record_error("recording_start", exc)
            raise
        if not ready.wait(RECORDER_START_TIMEOUT_S):
            self._record_error("recording_start_wait", TimeoutError("recording START timed out"))
        self.check_error()

    def append(self, row: Observation, submission: CommandSubmission | None = None) -> str | None:
        """接纳有效观测和已完整提交的目标。队列满时返回截断原因。"""
        with self._condition:
            self.check_error()
            if submission is None:
                if self.pending_segment_start:
                    return None
                command, timing = None, (0, 0)
            else:
                command, timing = submission.command, submission.action_timing
                if submission.stage != "complete" or command.arm_qpos is None or command.hand_qpos is None:
                    raise ValueError("Raw action requires a complete arm and hand submission")
                publish_ns, reply_ns = timing
                if publish_ns <= 0 or not row.observation_timestamp_ns <= publish_ns <= reply_ns:
                    raise ValueError("Raw action timing requires observation <= arm publication <= hand reply")
            if len(self._pending) >= MAX_PENDING_FRAMES:
                self.recording_truncated_reason = "recording_queue_full"
                return self.recording_truncated_reason
            self._pending.append((row, command, self.pending_segment_start, timing))
            self.pending_segment_start = False
            self._condition.notify()
        return None

    def _persist_submission_failures(self):
        if not self.submission_failures or self.submission_failure_path or self.submission_persistence_error:
            return
        assert self.staging_path is not None
        episode = self.staging_path.name.removeprefix(".tmp_")
        path = self.data_dir / f"{episode}.submission-failures.json"
        try:
            self.submission_failure_path = write_json(
                {"episode": episode, "collection_source": self.collection_source,
                 "events": self.submission_failures},
                path, overwrite=False,
            )
        except Exception as exc:
            self.submission_persistence_error = error_detail("submission_failure_write", exc)
            self.submission_persistence_error["path"] = str(path)
            logger.exception("Could not persist submission failures in %s: %s", path, self.submission_failures)

    def finish(
        self, *, save: bool, reason: str | None, wait: bool = True,
        on_interrupt: Callable[[KeyboardInterrupt], None] | None = None,
    ) -> RecordingCompletion | None:
        """wait=False 仅跳过等待 writer；Sidecar、目录发布和删除均同步执行。

        原期限内 writer 未就绪返回 None。最终结果和处置决定只提交一次。
        """
        if self.completion is not None:
            return self.completion
        while True:
            try:
                with self._condition:
                    if self.finish_request is None:
                        counts = self.hand.crc_counts if self.initial_xhand_crc else {}
                        delta = {key: counts[key] - initial for key, initial in self.initial_xhand_crc.items()}
                        deadline = time.monotonic() + RECORDER_STOP_TIMEOUT_S
                        self.finish_request = _FinishRequest(save, reason, deadline, delta)
                    request = self.finish_request
                    self._condition.notify()
                self._persist_submission_failures()
                with self._condition:
                    remaining = request.deadline - time.monotonic()
                    if self.writer_pending and not wait and remaining > 0:
                        return None
                    timed_out = not self._condition.wait_for(lambda: not self.writer_pending, remaining)
                break
            except KeyboardInterrupt as exc:
                if on_interrupt is None:
                    raise
                on_interrupt(exc)

        if timed_out:
            self._record_error("recording_stop_wait", TimeoutError("recording writer did not exit before the deadline"))
        elif self.error is None and self.staging_path is not None:
            staging = self.staging_path
            source = None
            try:
                if request.save and self.writer.frame_count > 0:
                    destination = staging.with_name(staging.name.removeprefix(".tmp_"))
                    source = staging.lstat()
                    self.published_path = publish(staging, destination)
                else:
                    shutil.rmtree(staging)
                self.staging_path = None
            except BaseException as exc:  # noqa: BLE001 — 文件处置失败由会话收尾统一报告。
                self._record_error("recording_disposition", exc)
                # rename 可能已经生效，但中断先于返回值赋值。只认本段目录，不能误认同名目标。
                if source is not None:
                    with suppress(OSError):
                        if os.path.samestat(source, destination.lstat()):
                            self.published_path = destination
                if self.published_path is not None or not os.path.lexists(staging):
                    self.staging_path = None

        with self._condition:
            self.completion = RecordingCompletion(
                request.save, request.reason, self._snapshot(self.error), self.error, timed_out,
                tuple(self._secondary_errors),
            )
        return self.completion

    def _write_episode(self, staging: Path, metadata, ready: threading.Event):
        try:
            self.writer.open(staging, metadata)
            ready.set()
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._pending or self.finish_request is not None)
                    finish = self.finish_request
                    if finish is not None:
                        if not finish.save:
                            return
                        if not self._pending:
                            break
                    item = self._pending.popleft()
                self.writer.append_frame(*item)
            self.writer.finish(
                finish.reason,
                recording_truncated_reason=self.recording_truncated_reason,
                xhand_crc_counts=finish.xhand_crc_counts,
            )
        except BaseException as exc:  # noqa: BLE001 — 写入失败及中断由控制线程处理。
            self._record_error("writer", exc)
            ready.set()  # 启动失败无需等待可能仍在阻塞的 close。
        finally:
            try:
                self.writer.close()
            except BaseException as exc:  # noqa: BLE001 — 关闭失败也须转交控制线程。
                self._record_error("writer_close", exc)
            finally:
                with self._condition:
                    self._pending.clear()
                    self.writer_pending = False
                    self._condition.notify()
