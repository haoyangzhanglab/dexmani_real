from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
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
        self.control_hz = float(control_hz)
        self.queue: Queue[tuple[Observation, RobotCommand | None, bool, tuple[int, int]]] = Queue(maxsize=16)
        self._writer_done = threading.Event()
        self._writer_done.set()  # 启动前无待回收的 writer。
        self._errors: list[tuple[str, BaseException]] = []
        self._error_lock = threading.Lock()
        self.recording_truncated_reason: str | None = None
        self.pending_segment_start = True
        self.finish_request: _FinishRequest | None = None
        self.completion: RecordingCompletion | None = None
        self.staging_path: Path | None = None
        self.published_path: Path | None = None
        self.writer: RawWriter | None = None
        self.hand = hand
        self.submission_failures: list[dict] = []
        self.submission_failure_path: Path | None = None
        self.submission_persistence_error: dict | None = None
        self.collection_source: CollectionSource | None = None
        self.initial_xhand_crc: dict[str, int] = {}

    @property
    def written_frames(self):
        return self.writer.frame_count if self.writer is not None else 0

    @property
    def writer_pending(self) -> bool:
        """Writer 尚未关闭文件、登记错误并释放排队数据。"""
        return not self._writer_done.is_set()

    @property
    def error(self) -> BaseException | None:
        with self._error_lock:
            return self._errors[0][1] if self._errors else None

    def _record_error(self, stage: str, error: BaseException) -> None:
        with self._error_lock:
            self._errors.append((stage, error))

    def check_error(self):
        error = self.error
        if error is not None:
            raise error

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
            "row_count": self.written_frames,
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
                args=(metadata, ready),
                name="episode-writer",
                daemon=False,
            )
            self._writer_done.clear()
            try:
                thread.start()
            except Exception:
                # KeyboardInterrupt 可能发生在线程启动后，仍须等 writer 自己报告完成。
                self._writer_done.set()
                raise
        except BaseException as exc:
            self._record_error("recording_start", exc)
            raise
        if not ready.wait(RECORDER_START_TIMEOUT_S):
            self._record_error("recording_start_wait", TimeoutError("recording START timed out"))
        self.check_error()

    def append(self, row: Observation, submission: CommandSubmission | None = None) -> str | None:
        """接纳有效观测和已完整提交的目标。队列满时返回截断原因。"""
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
        try:
            self.queue.put_nowait((row, command, self.pending_segment_start, timing))
        except Full:
            self.recording_truncated_reason = "recording_queue_full"
            return self.recording_truncated_reason
        self.pending_segment_start = False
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
        if self.finish_request is None:
            counts = self.hand.crc_counts if self.initial_xhand_crc else {}
            delta = {key: counts[key] - initial for key, initial in self.initial_xhand_crc.items()}
            self.finish_request = _FinishRequest(save, reason, time.monotonic() + RECORDER_STOP_TIMEOUT_S, delta)
        request = self.finish_request

        timed_out = False
        while True:
            try:
                self._persist_submission_failures()
                if not self.writer_pending:
                    break
                remaining = request.deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                if not wait:
                    return None
                # 完成事件由 writer 清理后设置，等待被中断也不会误报完成。
                self._writer_done.wait(remaining)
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
                if request.save and self.written_frames > 0:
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

        with self._error_lock:
            errors = tuple(self._errors)
        error = errors[0][1] if errors else None
        self.completion = RecordingCompletion(
            request.save, request.reason, self._snapshot(error), error, timed_out, errors[1:],
        )
        return self.completion

    def _write_episode(self, metadata, ready: threading.Event):
        try:
            self.writer = RawWriter(self.staging_path, control_hz=self.control_hz)
            self.writer.open(metadata)
            ready.set()
            while True:
                finish = self.finish_request
                if finish is not None and not finish.save:
                    return
                try:
                    item = self.queue.get(timeout=0.05) if finish is None else self.queue.get_nowait()
                except Empty:
                    # 仅取帧前已登记的请求能保证生产者已停止，避免超时后漏掉末帧。
                    if finish is not None:
                        break
                    continue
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
                if self.writer is not None:
                    self.writer.close()
            except BaseException as exc:  # noqa: BLE001 — 关闭失败也须转交控制线程。
                self._record_error("writer_close", exc)
            finally:
                while True:
                    try:
                        self.queue.get_nowait()
                    except Empty:
                        break
                self._writer_done.set()
