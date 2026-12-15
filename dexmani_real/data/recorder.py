"""控制线程提交快照与处置决定，单个后台线程顺序写入一条 Raw。"""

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

from dexmani_real.data.schema import camera_metadata
from dexmani_real.data.writer import RawWriter
from dexmani_real.utils.io import publish, write_json
from dexmani_real.utils.log import error_detail

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dexmani_real.geometry.camera import CameraSnapshot
    from dexmani_real.robot.commands import CommandSubmission, RobotCommand
    from dexmani_real.robot.xhand.process import XHandProcess
    from dexmani_real.sensors.observation import Observation

CollectionSource = Literal["teleop", "policy_rollout", "dagger_intervention"]

logger = logging.getLogger(__name__)
RECORDER_START_TIMEOUT_S = 10.0
RECORDER_STOP_TIMEOUT_S = 60.0
MAX_PENDING_FRAMES = 16


def _reserve_episode(directory: Path, index: int | None) -> Path:
    """以暂存目录占用段名。自动命名允许加后缀，指定编号必须原样使用。"""
    directory.mkdir(parents=True, exist_ok=True)
    name = f"episode_{time.strftime('%Y%m%d_%H%M%S')}" if index is None else f"episode_{index:03d}"
    suffix = 0
    while True:
        episode = f"{name}_{suffix}" if suffix else name
        staging = directory / f".tmp_{episode}"
        try:
            staging.mkdir()
        except FileExistsError:
            pass
        else:
            # 拿到段名后再查成品和故障记录，防止并发录制覆盖同名数据。
            sidecar = directory / f"{episode}.submission-failures.json"
            if not os.path.lexists(directory / episode) and not os.path.lexists(sidecar):
                return staging
            staging.rmdir()
        if index is not None:
            raise FileExistsError(f"explicit episode name already exists: {directory / episode}")
        suffix += 1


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
        self.writer = RawWriter(control_hz=control_hz, tactile_max_age_s=hand.cfg.tactile_max_age_s)
        self._pending: deque[tuple[Observation, RobotCommand | None, bool, tuple[int, int]]] = deque()
        self._condition = threading.Condition()
        self.writer_pending = False
        self._errors: list[tuple[str, BaseException]] = []
        self.recording_truncated_reason: str | None = None
        self.pending_segment_start = True
        self._finish_request: _FinishRequest | None = None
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
            self._errors.append((stage, error))

    @property
    def error(self) -> BaseException | None:
        return self._errors[0][1] if self._errors else None

    @property
    def finish_requested(self) -> bool:
        return self._finish_request is not None

    def check_error(self):
        if (error := self.error) is not None:
            raise error

    def mark_gap(self):
        self.pending_segment_start = True

    def result(self):
        """返回已缓存的终态，或未处置文件时的观测快照。"""
        if self.completion is not None:
            return self.completion.raw
        return self._snapshot(pending=self.writer_pending or (self.staging_path is not None and self.error is None))

    def _snapshot(self, *, pending=False):
        error = self.error
        # 超时是最终失败，即使后台 writer 仍未退出。
        if self.published_path is not None:
            status = "published"
        elif pending:
            status = "pending"
        else:
            status = "failed" if error is not None else "not_published"
        raw: dict[str, object] = {
            "status": status,
            "submission_failure_path": str(self.submission_failure_path) if self.submission_failure_path else None,
            "submission_persistence_error": self.submission_persistence_error,
            "path": str(self.published_path) if self.published_path else None,
            "staging_path": str(self.staging_path) if self.staging_path else None,
            "row_count": self.writer.frame_count,
            "error": (str(error) or type(error).__name__) if error is not None else None,
            "recording_truncated_reason": self.recording_truncated_reason,
            "xhand_crc_counts": self._finish_request.xhand_crc_counts if self._finish_request else {},
        }
        if self.published_path is not None:
            raw["segment_lengths"] = self.writer.segment_lengths
        if self.submission_failures and self.submission_failure_path is None:
            raw["submission_failures"] = self.submission_failures.copy()
        return raw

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
            parameters = {
                **effective_parameters,
                "tactile_reset": self.hand.tactile_reset_metadata,
                "tactile_calibration": self.hand.tactile_calibration_metadata,
            }
            metadata = {
                **camera_metadata(camera_snapshot),
                "task_label": task_label,
                "collection_source": collection_source,
                "effective_parameters": json.dumps(parameters, allow_nan=False),
            }
            self.staging_path = _reserve_episode(self.data_dir, episode_index)
            ready = threading.Event()
            thread = threading.Thread(
                target=self._write_episode, args=(metadata, ready), name="episode-writer", daemon=False
            )
            self.writer_pending = True
            thread.start()
        except BaseException as exc:
            # 中断可能发生在启动线程后，只有普通启动错误能排除 writer 仍在运行。
            if isinstance(exc, Exception):
                self.writer_pending = False
            self._record_error("recording_start", exc)
            raise
        if not ready.wait(RECORDER_START_TIMEOUT_S):
            self._record_error("recording_start_wait", TimeoutError("recording START timed out"))
        self.check_error()

    def append(self, row: Observation, submission: CommandSubmission | None = None) -> str | None:
        """接纳有效观测和已完整提交的目标。队列满时返回截断原因。"""
        with self._condition:
            self.check_error()
            if self.finish_requested:
                raise RuntimeError("cannot append after recording finish was requested")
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
                {"episode": episode, "collection_source": self.collection_source, "events": self.submission_failures},
                path,
                overwrite=False,
            )
        except Exception as exc:
            self.submission_persistence_error = error_detail("submission_failure_write", exc)
            self.submission_persistence_error["path"] = str(path)
            logger.exception("Could not persist submission failures in %s: %s", path, self.submission_failures)

    def request_finish(self, *, save: bool, reason: str | None) -> None:
        """控制线程只提交一次。写盘线程排空要保存的帧，丢弃时直接关闭。"""
        if self.finish_requested:
            raise RuntimeError("recording finish already requested")
        counts = self.hand.crc_counts if self.initial_xhand_crc else {}
        delta = {key: counts[key] - initial for key, initial in self.initial_xhand_crc.items()}
        request = _FinishRequest(save, reason, time.monotonic() + RECORDER_STOP_TIMEOUT_S, delta)
        with self._condition:
            # writer 取得锁后才能读请求。先唤醒，避免中断重试时留下未通知的请求。
            self._condition.notify()
            self._finish_request = request

    def poll_finish(self) -> RecordingCompletion | None:
        """段间不等待 writer。故障旁路记录和最终文件处置仍由控制线程同步完成。"""
        return self._complete(wait=False)

    def wait_finish(self) -> RecordingCompletion:
        """退出时沿用首次请求的截止时间，重复等待返回同一结果。"""
        result = self._complete(wait=True)
        assert result is not None
        return result

    def _complete(self, *, wait: bool) -> RecordingCompletion | None:
        if self.completion is not None:
            return self.completion
        request = self._finish_request
        if request is None:
            raise RuntimeError("request_finish must precede polling or waiting")
        self._persist_submission_failures()
        with self._condition:
            remaining = request.deadline - time.monotonic()
            if self.writer_pending and not wait and remaining > 0:
                return None
            timed_out = not self._condition.wait_for(lambda: not self.writer_pending, remaining)

        if timed_out:
            self._record_error("recording_stop_wait", TimeoutError("recording writer did not exit before the deadline"))
        elif self.error is None and self.staging_path is not None:
            self._dispose(self.staging_path, save=request.save)

        with self._condition:
            self.completion = RecordingCompletion(
                request.save, request.reason, self._snapshot(), self.error, timed_out, tuple(self._errors[1:])
            )
        return self.completion

    def _dispose(self, staging: Path, *, save: bool):
        """writer 已成功关闭。只发布非空段，处置异常留给会话报告。"""
        source = None
        try:
            if save and self.writer.frame_count:
                destination = staging.with_name(staging.name.removeprefix(".tmp_"))
                source = staging.lstat()
                self.published_path = publish(staging, destination)
            else:
                shutil.rmtree(staging)
            self.staging_path = None
        except BaseException as exc:  # noqa: BLE001 — 包括发布中断，统一上报给会话。
            self._record_error("recording_disposition", exc)
            # rename 可能已生效，但中断先于赋值。按 inode 认领，不能误认同名目标。
            if source is not None:
                with suppress(OSError):
                    if os.path.samestat(source, destination.lstat()):
                        self.published_path = destination
            if self.published_path is not None or not os.path.lexists(staging):
                self.staging_path = None

    def _write_episode(self, metadata, ready: threading.Event):
        try:
            assert self.staging_path is not None
            self.writer.open(self.staging_path, metadata)
            ready.set()
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._pending or self.finish_requested)
                    finish = self._finish_request
                    if finish is not None and not finish.save:
                        return
                    if finish is not None and not self._pending:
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
            with self._condition:
                self._pending.clear()
                self.writer_pending = False
                self._condition.notify()
