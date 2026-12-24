"""后台按设备序号写入原生流，停机后合并控制拍和提交回执。"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast
from uuid import uuid4

import h5py
import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.actions import ACTION_SEMANTICS
from dexmani_real.datasets.raw import rgbd, schema
from dexmani_real.datasets.raw.rgbd import camera_metadata
from dexmani_real.datasets.raw.schema import CollectionSource, RawDataError, RecordedCommand
from dexmani_real.observations.alignment import HISTORY_SAMPLES
from dexmani_real.observations.snapshot import TICK_DTYPE
from dexmani_real.robots.commands import CommandSubmission, HandHold
from dexmani_real.robots.xhand.feedback import TACTILE_SCALE_DIVISOR
from dexmani_real.utils.io import publish, write_json
from dexmani_real.utils.timing import SERVICE_POLL_S

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dexmani_real.actions import ActionRequest
    from dexmani_real.geometry.camera import CameraSnapshot
    from dexmani_real.robots.xhand.process import XHandProcess


logger = logging.getLogger(__name__)

STAGING_PREFIX = ".tmp_"


def submission_failure_path(episode: Path) -> Path:
    return episode.with_name(f"{episode.name}.submission-failures.json")


def published_raw_path(requested: Path) -> Path:
    resolved = requested.resolve()
    if requested.name.startswith(STAGING_PREFIX) or resolved.name.startswith(STAGING_PREFIX):
        raise RawDataError(f"unpublished Raw: {requested}")
    return resolved


def discover_episode_dirs(input_root: str | Path) -> tuple[Path, ...]:
    requested_path = Path(input_root).expanduser()
    if (requested_path / "data.h5").is_file():
        episode = published_raw_path(requested_path)
        return (requested_path.absolute() if requested_path.is_symlink() else episode,)
    root = requested_path.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    episodes = tuple(sorted(p for p in root.iterdir() if p.name.startswith("episode_") and p.is_dir()))
    if not episodes:
        raise FileNotFoundError(f"no episode directories found in {root}")
    return episodes


class RecordingCompletion(NamedTuple):
    raw: dict
    errors: tuple[tuple[str, BaseException], ...]


@dataclass
class EpisodeFiles:
    staging: Path | None = None
    published: Path | None = None

    def reserve(self, directory: Path, index: int | None) -> Path:
        """以暂存目录占用段名。自动命名允许加后缀，指定编号必须原样使用。"""
        directory.mkdir(parents=True, exist_ok=True)
        name = f"episode_{time.strftime('%Y%m%d_%H%M%S')}" if index is None else f"episode_{index:03d}"
        suffix = 0
        while True:
            episode = f"{name}_{suffix}" if suffix else name
            staging = directory / f"{STAGING_PREFIX}{episode}"
            try:
                staging.mkdir()
            except FileExistsError:
                pass
            else:
                # 拿到段名后再查成品和故障记录，防止并发录制覆盖同名数据。
                destination = directory / episode
                if not os.path.lexists(destination) and not os.path.lexists(submission_failure_path(destination)):
                    self.staging = staging
                    return staging
                staging.rmdir()
            if index is not None:
                raise FileExistsError(f"explicit episode name already exists: {directory / episode}")
            suffix += 1

    @property
    def destination(self) -> Path:
        assert self.staging is not None
        return self.staging.with_name(self.staging.name.removeprefix(STAGING_PREFIX))

    def finalize(self, *, save, rows, collection_source, truncated_reason, errors, summary) -> RecordingCompletion:
        submission_failures = summary["submission_failures"]
        if not errors and save and rows and self.staging is not None:
            try:
                write_json(summary, self.staging / "episode.json")
                self._dispose(save=True)
            except BaseException as exc:  # noqa: BLE001 — 发布中断也要报告实际落盘位置。
                errors.append(("recording_disposition", exc))

        # 只有无法随 Raw 发布的故障才单独保存。丢弃前写入，避免段名被复用。
        failure_path = None
        if self.staging is not None:
            discard = not errors
            if submission_failures:
                try:
                    path = submission_failure_path(self.destination)
                    write_json(
                        {"collection_source": collection_source, "events": submission_failures}, path, overwrite=False
                    )
                    failure_path = str(path)
                except Exception as exc:  # noqa: BLE001 — 报告失败也不改变丢弃决定。
                    errors.append(("submission_failure_write", exc))
                    logger.error("未能保存提交故障 %s", submission_failures)
            if discard:
                try:
                    self._dispose(save=False)
                except BaseException as exc:  # noqa: BLE001 — 汇总丢弃失败并保留暂存路径。
                    errors.append(("recording_disposition", exc))

        raw: dict[str, object] = {
            "status": "published" if self.published else "failed" if errors else "not_published",
            "path": self.published.name if self.published else None,
            "staging_path": str(self.staging) if self.staging else None,
            "row_count": rows,
            "recording_truncated_reason": truncated_reason,
            "submission_failure_path": failure_path,
        }
        return RecordingCompletion(raw, tuple(errors))

    def _dispose(self, *, save: bool) -> None:
        """只处置已成功关闭的录制。发布中断时按 inode 认领，不能误认同名目标。"""
        staging = self.staging
        assert staging is not None
        source = None
        try:
            if save:
                destination = self.destination
                source = staging.lstat()
                self.published = publish(staging, destination)
            else:
                shutil.rmtree(staging)
            self.staging = None
        except BaseException:
            if source is not None:
                with suppress(OSError):
                    if os.path.samestat(source, destination.lstat()):
                        self.published = destination
            if self.published is not None or not os.path.lexists(staging):
                self.staging = None
            raise


def command_rows(commands, receipts):
    rows = np.zeros(len(commands), schema.COMMAND_DTYPE)
    for key in ("arm_target", "hand_target", "request", "previous_arm_error_rad", "arm_error_rad"):
        rows[key].fill(np.nan)
    rows["sdk_codes"].fill(-1)
    rows["request_slot"] = rows["action_index"] = -1
    for row, entry in zip(rows, commands, strict=True):
        row["tick"] = entry.tick
        attempt, request = entry.attempt, entry.request
        if request is None:
            row["source"] = "hold"
            row["kind"] = "hand_hold" if isinstance(attempt, HandHold) else "arm_hold"
        else:
            row["source"], row["kind"] = request.source, "resend" if request.resend else "new"
            row["hand_mapping"] = request.mapping or ""
            row["request"][: len(request.values)] = request.values
            row["request_size"] = len(request.values)
            row["request_slot"], row["action_index"] = request.request_slot, request.action_index
        for key in ("stage", "attempt_ns", "submit_by_ns", "hand_confirmed_ns", "hand_request_id"):
            row[key] = getattr(attempt, key) or 0
        row["hand_feedback_ns"] = attempt.hand_feedback_timestamp_ns or 0
        if isinstance(attempt, CommandSubmission):
            for key in ("command_id", "overcurrent", "arm_expires_ns", "arm_published_ns"):
                row[key] = getattr(attempt, key) or 0
            for evidence in (attempt.arm_tracking, receipts.get(attempt.command_id, {})):
                for key, value in evidence.items():
                    row[key] = value
            arm = attempt.command.arm_qpos
            if arm is not None and arm.shape == row["arm_target"].shape:
                row["arm_target"] = arm
            hand = attempt.command.hand_qpos
        else:
            hand = attempt.hand_target
        if hand is not None and hand.shape == row["hand_target"].shape:
            row["hand_target"] = hand
        for i, write in enumerate(attempt.hand_writes):
            row["sdk_started_ns"][i] = write.started_ns
            row["sdk_reply_ns"][i] = write.reply_ns or 0
            if write.return_code is not None:
                row["sdk_codes"][i] = write.return_code
    return rows


class RawEpisodeWriter:
    def __init__(self, *, control_hz):
        self.control_hz = float(control_hz)
        self.files = ExitStack()
        self.num_ticks = 0
        self.first_rgb_ns = None
        self.last_color_number = None

    def open(self, path: Path, metadata, streams):
        parameters = json.dumps(metadata["effective_parameters"], allow_nan=False)
        self.path = path
        self.data = self.files.enter_context(h5py.File(path / "data.h5", "w"))
        self.data.create_group("meta").attrs.update(
            {**metadata, "effective_parameters": parameters},
            schema_version=SCHEMA_VERSION,
            termination_reason="recording_incomplete",
            control_hz=self.control_hz,
            **ACTION_SEMANTICS,
            joint_units="rad",
            **{f"{device}_joint_names": json.dumps(names) for device, names in schema.JOINT_NAMES.items()},
            hand_tactile_finger_order=schema.TACTILE_FINGER_ORDER,
            hand_tactile_scale_divisor=TACTILE_SCALE_DIVISOR,
        )
        group = self.data.create_group("streams")
        self.datasets = {}
        for name, stream in streams.items():
            dtype = stream.dtype
            if name == "camera":
                dtype = np.dtype([(k, dtype[k]) for k in dtype.names if k not in ("rgb", "depth")])
                self.open_camera(metadata, group)
            self.datasets[name] = group.create_dataset(name, (0,), maxshape=(None,), chunks=(32,), dtype=dtype)

    def open_camera(self, metadata, group):
        import av

        shape = metadata["camera_depth_height"], metadata["camera_depth_width"]
        self.depth = group.create_dataset(
            "depth",
            (0, *shape),
            maxshape=(None, *shape),
            dtype="u2",
            chunks=(1, *shape),
            shuffle=True,
            compression="gzip",
            compression_opts=1,
        )
        self.video = self.files.enter_context(av.open(str(self.path / "rgb.mp4"), "w", format="mp4"))
        fps = metadata["effective_parameters"]["camera_config"]["fps"]
        self.stream = cast(av.video.stream.VideoStream, self.video.add_stream("libx264rgb", rate=fps))
        self.stream.width, self.stream.height = metadata["camera_color_width"], metadata["camera_color_height"]
        self.stream.pix_fmt = "rgb24"
        self.stream.options = {"crf": "0", "preset": "ultrafast"}
        self.stream.codec_context.thread_count = 1
        self.stream.time_base = self.stream.codec_context.time_base = rgbd.RGB_TIME_BASE
        self.video.start_encoding()
        self.files.callback(self._encode, None)

    def _encode(self, frame):
        self.video.mux(self.stream.encode(frame))

    def append(self, name, rows):
        ds = self.datasets[name]
        start = len(ds)
        ds.resize(start + len(rows), axis=0)
        if name == "camera":
            import av

            self.depth.resize(start + len(rows), axis=0)
            self.depth[start:] = rows["depth"]
            for row in rows:
                if row["color_frame_number"] == self.last_color_number:
                    continue
                self.last_color_number = row["color_frame_number"]
                stamp = int(row["rgb_timestamp_ns"])
                if self.first_rgb_ns is None:
                    self.first_rgb_ns = stamp
                frame = av.VideoFrame.from_ndarray(row["rgb"], format="rgb24")
                frame.pts = rgbd.rgb_pts(stamp - self.first_rgb_ns)
                frame.time_base = rgbd.RGB_TIME_BASE
                self._encode(frame)
            rows = rows[list(ds.dtype.names)].astype(ds.dtype)
        ds[start:] = rows

    def finish(self, reason, ticks, commands, receipts, events, recording_truncated_reason=None):
        control = self.data.create_group("control")
        control["ticks"] = np.asarray(ticks, dtype=TICK_DTYPE)
        control["commands"] = command_rows(commands, receipts)
        control["events"] = np.asarray(events, dtype=schema.EVENT_DTYPE)
        self.num_ticks = len(ticks)
        attrs = self.data["meta"].attrs
        if recording_truncated_reason:
            attrs["recording_truncated_reason"] = recording_truncated_reason
        attrs["termination_reason"] = schema.termination_reason(reason, self.path)

    def close(self):
        self.files.close()


RECORDER_START_TIMEOUT_S = 10.0
RECORDER_STOP_TIMEOUT_S = 60.0


class EpisodeRecorder:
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
        return len(self.ticks) - 1

    def add_event(self, name: str, stamp_ns: int | None = None) -> None:
        timestamp = time.monotonic_ns() if stamp_ns is None else stamp_ns
        self.events.append((timestamp, self.tick_index, name))

    def add_command(self, attempt: CommandSubmission | HandHold, *, request: ActionRequest | None = None) -> None:
        """物理提交前即登记，才能追溯部分成功或未确认的请求。"""
        self.commands.append(RecordedCommand(self.tick_index, attempt, request))

    def truncate(self, reason: str) -> None:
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

    def seal(self) -> None:
        """等待保存决定时，后续采样不能混入本轮。无法确定边界的录制不得发布。"""
        try:
            if self._hand is not None:
                self._hand.on_hold = None
                self._hand = None
            self._sequences(freeze=True)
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

    def finish(self, *, save, summary, arm_receipts=None, service=None):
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
