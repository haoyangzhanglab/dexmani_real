import json
import os
import shutil
import threading
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import cast
from uuid import uuid4

import av
import h5py
import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.actions import ACTION_SEMANTICS
from dexmani_real.datasets.raw import rgbd, schema
from dexmani_real.datasets.raw.schema import RawDataError, RecordedCommand
from dexmani_real.observations.alignment import HISTORY_SAMPLES
from dexmani_real.observations.snapshot import TICK_DTYPE
from dexmani_real.robots.commands import CommandSubmission, HandHold
from dexmani_real.robots.xhand.feedback import TACTILE_SCALE_DIVISOR
from dexmani_real.utils import SERVICE_POLL_S, logger, reject_if, require
from dexmani_real.utils.io import publish, write_json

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
    require(root.is_dir(), root, NotADirectoryError)
    episodes = tuple(sorted(p for p in root.iterdir() if p.name.startswith("episode_") and p.is_dir()))
    require(episodes, f"no episode directories found in {root}", FileNotFoundError)
    return episodes


def reserve(directory, index):
    """以暂存目录独占本轮名称，提交时再以 RENAME_NOREPLACE 保护最终目录。"""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S_%f")
    name = f"episode_{stamp}" if index is None else f"episode_{index:03d}"
    staging, target = directory / (STAGING_PREFIX + name), directory / name
    staging.mkdir()
    if any(map(os.path.lexists, (target, submission_failure_path(target)))):
        staging.rmdir()
        raise FileExistsError(target)
    return staging, target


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
            row["source"], row["kind"] = request.source, "new"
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
            for key, value in receipts.get(attempt.command_id, {}).items():
                row[key] = value
            arm = attempt.command.arm_qpos
            if arm is not None and arm.shape == row["arm_target"].shape:
                row["arm_target"] = arm
                sample = attempt.arm_feedback
                if sample is not None:
                    row["arm_feedback_ns"] = sample["timestamp_ns"]
                    row["arm_feedback_sequence"] = sample["sequence"]
                    row["arm_error_rad"] = arm - sample["qpos"]
                    if attempt.previous_arm_target is not None:
                        row["previous_command_id"] = attempt.previous_command_id
                        row["previous_arm_error_rad"] = attempt.previous_arm_target - sample["qpos"]
            hand = attempt.command.hand_qpos
        else:
            hand = attempt.hand_target
        if hand is not None and hand.shape == row["hand_target"].shape:
            row["hand_target"] = hand
        if write := attempt.hand_write:
            row["sdk_started_ns"][0] = write.started_ns
            row["sdk_reply_ns"][0] = write.reply_ns or 0
            if write.return_code is not None:
                row["sdk_codes"][0] = write.return_code
    return rows


class RawEpisodeWriter(ExitStack):
    def __init__(self, *, control_hz):
        super().__init__()
        self.control_hz = float(control_hz)
        self.num_ticks, self.first_rgb_ns, self.last_color_number = 0, None, None

    def open(self, path: Path, metadata, streams):
        parameters = json.dumps(metadata["effective_parameters"], allow_nan=False)
        self.path = path
        self.data = self.enter_context(h5py.File(path / "data.h5", "w"))
        names = {f"{k}_joint_names": json.dumps(v) for k, v in schema.JOINT_NAMES.items()}
        attrs = self.data.create_group("meta").attrs
        attrs.update(metadata | names | ACTION_SEMANTICS | {"effective_parameters": parameters})
        attrs.update(schema_version=SCHEMA_VERSION, control_hz=self.control_hz, joint_units="rad")
        attrs.update(
            hand_tactile_finger_order=schema.TACTILE_FINGER_ORDER, hand_tactile_scale_divisor=TACTILE_SCALE_DIVISOR
        )
        attrs["termination_reason"] = "recording_incomplete"
        group = self.data.create_group("streams")
        self.datasets = {}
        for name, stream in streams.items():
            dtype = stream.dtype
            if name == "camera":
                dtype = np.dtype([(k, dtype[k]) for k in dtype.names if k not in ("rgb", "depth")])
                self.open_camera(metadata, group)
            self.datasets[name] = group.create_dataset(name, (0,), maxshape=(None,), chunks=(32,), dtype=dtype)

    def open_camera(self, metadata, group):
        shape = metadata["camera_depth_height"], metadata["camera_depth_width"]
        compression = {"shuffle": True, "compression": "gzip", "compression_opts": 1}
        self.depth = group.create_dataset(
            "depth", (0, *shape), maxshape=(None, *shape), dtype="u2", chunks=(1, *shape), **compression
        )
        self.video = self.enter_context(av.open(str(self.path / "rgb.mp4"), "w", format="mp4"))
        fps = metadata["effective_parameters"]["camera_config"]["fps"]
        self.stream = cast(av.video.stream.VideoStream, self.video.add_stream("libx264rgb", rate=fps))
        self.stream.width, self.stream.height = metadata["camera_color_width"], metadata["camera_color_height"]
        self.stream.pix_fmt, self.stream.options = "rgb24", {"crf": "0", "preset": "ultrafast"}
        self.stream.codec_context.thread_count = 1
        self.stream.time_base = self.stream.codec_context.time_base = rgbd.RGB_TIME_BASE
        self.video.start_encoding()
        self.callback(self._encode, None)

    def _encode(self, frame):
        self.video.mux(self.stream.encode(frame))

    def append(self, name, rows):
        ds = self.datasets[name]
        start = len(ds)
        ds.resize(start + len(rows), axis=0)
        if name == "camera":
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
                frame.pts, frame.time_base = rgbd.rgb_pts(stamp - self.first_rgb_ns), rgbd.RGB_TIME_BASE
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


class EpisodeRecorder:
    """DexRoam 的采集、待发布、处置三阶段。每轮只有一个写线程和一次保存决定。"""

    def __init__(self, data_dir, *, control_hz, arm_results):
        self.directory, self.episode_id = Path(data_dir), uuid4().hex
        self.writer = RawEpisodeWriter(control_hz=control_hz)
        self.arm_results, self.receipt_cursor = arm_results, arm_results.latest_sequence
        self.receipts: dict[int, dict] = {}
        self.ticks: list[np.ndarray] = []
        self.commands: list[RecordedCommand] = []
        self.events: list[tuple[int, int, str]] = []
        self.errors: list[tuple[str, BaseException]] = []
        self.raw: dict = {"status": "pending"}
        self.truncated: str | None = None
        self.lock = threading.Lock()
        self.end: dict | None = None
        self.ready, self.done, self.closed = (threading.Event() for _ in range(3))
        self.closed.set()
        self.hand = None
        self.staging: Path | None = None

    @property
    def tick_index(self):
        return len(self.ticks) - 1

    def add_event(self, name, stamp_ns):
        self.events.append((time.monotonic_ns() if stamp_ns is None else stamp_ns, self.tick_index, name))

    def _collect_receipts(self):
        # 只收本轮。下次发布前取上一拍回执，停稳后补齐末拍和晚到的回执。
        stop = self.arm_results.latest_sequence
        for seq in range(self.receipt_cursor + 1, stop + 1):
            reply = self.arm_results.read_sequence(seq)
            self.receipts[reply.pop("command_id")] = reply
        self.receipt_cursor = stop

    def add_command(self, attempt, *, request=None):
        if isinstance(attempt, CommandSubmission):
            self._collect_receipts()
        # 提交前登记同一可变回执，部分写入或超时也能在封口时还原。
        self.commands.append(RecordedCommand(self.tick_index, attempt, request))

    def start(self, streams, metadata, camera_snapshot, hand, episode_index=None):
        self.source = metadata["collection_source"]
        metadata = dict(metadata, episode_id=self.episode_id, hand_enabled=hand is not None)
        if camera_snapshot:
            metadata.update(rgbd.camera_metadata(camera_snapshot))
        self.streams = {k: v for k, v in streams.items() if camera_snapshot or k not in ("camera", "cloud")}
        self.cursor = {
            k: max(1, s.latest_sequence + 1 - (1 if k in ("vr", "cloud") else HISTORY_SAMPLES))
            for k, s in self.streams.items()
        }
        if hand:
            self.streams["overcurrent"] = hand.io.warnings
            self.cursor["overcurrent"] = hand.io.warnings.latest_sequence + 1
            metadata["effective_parameters"] = metadata["effective_parameters"] | hand.tactile_metadata
        self.staging, self.target = reserve(self.directory, episode_index)
        thread = threading.Thread(target=self._write, args=(metadata,), name="episode-writer")
        self.closed.clear()
        try:
            thread.start()
        except BaseException:
            self.closed.set()
            raise
        require(self.ready.wait(10), "Raw writer startup", TimeoutError)
        self.check_accepting()
        if hand:
            hand.on_hold = self.add_command
            self.hand = hand

    def _write(self, metadata):
        try:
            assert self.staging
            with self.writer:
                self.writer.open(self.staging, metadata, self.streams)
                self.ready.set()
                while not self.done.wait(0.01):
                    self._drain()
                if self.save and not self.errors:
                    self._drain()
                    self.writer.finish(
                        self.reason, self.ticks, self.commands, self.receipts, self.events, self.truncated
                    )
        except BaseException as exc:  # noqa: BLE001
            self.errors.append(("writer", exc))
        finally:
            self.closed.set()
            self.ready.set()

    def check_accepting(self):
        if self.errors:
            raise self.errors[0][1]
        reject_if(self.done.is_set(), "recording closed", RuntimeError)

    def seal(self):
        # 只冻结最后的来源序号，等待操作员决定期间不再接收新样本。
        if self.hand:
            self.hand.on_hold = None
        with self.lock:
            if self.end is None:
                self.end = {k: s.latest_sequence for k, s in self.streams.items()}
                self._collect_receipts()

    def _drain(self):
        with self.lock:
            limits = self.end if self.end is not None else {k: s.latest_sequence for k, s in self.streams.items()}
        for name, last in limits.items():
            while (start := self.cursor[name]) <= last:
                stop = min(last + 1, start + 4) if name == "camera" else last + 1
                self.writer.append(name, self.streams[name].read_range(start, stop))
                self.cursor[name] = stop

    @property
    def writer_timed_out(self):
        return self.done.is_set() and not self.closed.is_set() and time.monotonic() >= self.deadline

    def finish(self, save, summary, service=None):
        if self.raw["status"] != "pending":
            return True
        if not self.done.is_set():
            self.save, self.reason = save, summary["termination_reason"]
            self.deadline = time.monotonic() + 60
            if self.end is None:
                self.errors.append(("seal", RuntimeError("Raw streams not sealed")))
            self.done.set()
        while not self.closed.wait(SERVICE_POLL_S):
            if self.writer_timed_out:
                self.errors.append(("writer", TimeoutError("recording writer timeout")))
                break
            if service and not service():
                return False
        stage, rows = self.staging, self.writer.num_ticks
        published = sidecar = None
        if stage and self.save and rows and not self.errors:
            try:
                write_json({**summary, "episode_id": self.episode_id}, stage / "episode.json")
                original = stage.stat()
                try:
                    publish(stage, self.target)
                finally:
                    if not stage.exists() and self.target.exists() and os.path.samestat(original, self.target.stat()):
                        published = self.target.name
            except BaseException as exc:  # noqa: BLE001
                self.errors.append(("recording_disposition", exc))
        if stage and not published:
            try:
                if failures := summary["submission_failures"]:
                    path = submission_failure_path(self.target)
                    write_json({"collection_source": self.source, "events": failures}, path, overwrite=False)
                    sidecar = str(path)
                if not self.errors:
                    shutil.rmtree(stage)
            except BaseException as exc:  # noqa: BLE001
                self.errors.append(("recording_disposition", exc))
        status = "published" if published else "failed" if self.errors else "not_published"
        self.raw = {"status": status, "path": published, "row_count": rows, "submission_failure_path": sidecar}
        self.raw.update(
            staging_path=str(stage) if stage and stage.exists() else None, recording_truncated_reason=self.truncated
        )
        logger.info("Raw %s · %d 拍 · %s", status, rows, published or stage)
        return True
