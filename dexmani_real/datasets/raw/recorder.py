import json
import os
import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import cast
from uuid import uuid4
import av
import h5py
import numpy as np
from dexmani_real import SCHEMA_VERSION
from dexmani_real.actions import ACTION_SEMANTICS, ActionRequest
from dexmani_real.datasets.raw import rgbd, schema
from dexmani_real.observations.alignment import HISTORY_SAMPLES
from dexmani_real.observations.snapshot import TICK_DTYPE
from dexmani_real.robots.commands import CommandSubmission, HandHold
from dexmani_real.robots.xhand.feedback import TACTILE_SCALE_DIVISOR
from dexmani_real.utils import SERVICE_POLL_S, logger, reject_if, require
from dexmani_real.utils.io import publish, write_json

def submission_failure_path(episode: Path) -> Path:
    return episode.with_name(f"{episode.name}.submission-failures.json")

def reserve(directory, index):  # 以暂存目录独占本轮名称，提交时再以 RENAME_NOREPLACE 保护最终目录。
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S_%f")
    name = f"episode_{stamp}" if index is None else f"episode_{index:03d}"
    staging, target = directory / (schema.STAGING_PREFIX + name), directory / name
    staging.mkdir()
    if any(map(os.path.lexists, (target, submission_failure_path(target)))):
        staging.rmdir()
        raise FileExistsError(target)
    return staging, target

def _arm_fields(row, attempt, previous, receipt):
    for key in ("command_id", "overcurrent", "arm_expires_ns", "arm_published_ns"):
        row[key] = getattr(attempt, key) or 0
    for key, value in receipt.items():
        row[key] = value
    if (arm := attempt.command.arm_qpos) is None or arm.shape != row["arm_target"].shape:
        return
    row["arm_target"] = arm
    if (sample := attempt.arm_feedback) is None:
        return
    row["arm_feedback_ns"], row["arm_feedback_sequence"] = sample["timestamp_ns"], sample["sequence"]
    row["arm_error_rad"] = arm - sample["qpos"]
    if previous is not None and previous.command.arm_qpos is not None:
        row["previous_command_id"], row["previous_arm_error_rad"] = previous.command_id, previous.command.arm_qpos - sample["qpos"]

def command_rows(commands, receipts):
    rows = np.zeros(len(commands), schema.COMMAND_DTYPE)
    for key in ("arm_target", "hand_target", "request", "previous_arm_error_rad", "arm_error_rad"):
        rows[key].fill(np.nan)
    rows["sdk_codes"] = rows["request_slot"] = rows["action_index"] = -1
    previous = None
    for row, (tick, attempt, request) in zip(rows, commands, strict=True):
        row["tick"] = tick
        if request:
            row["source"], row["kind"], row["hand_mapping"] = request.source, "new", request.mapping or ""
            size = len(request.values)
            row["request_size"] = size
            row["request"][:size] = request.values
            row["request_slot"], row["action_index"] = request.request_slot, request.action_index
        else:
            row["source"] = "hold"
            row["kind"] = "hand_hold" if isinstance(attempt, HandHold) else "arm_hold"
        for key in ("stage", "attempt_ns", "submit_by_ns", "hand_confirmed_ns", "hand_request_id", "hand_feedback_ns"):
            row[key] = getattr(attempt, key) or 0
        if isinstance(attempt, CommandSubmission):
            _arm_fields(row, attempt, previous, receipts[attempt.command_id])
            if attempt.stage == "complete":
                previous = attempt
        if (hand := attempt.hand_target) is not None and hand.shape == row["hand_target"].shape:
            row["hand_target"] = hand
        if write := attempt.hand_write:
            row["sdk_started_ns"][0], row["sdk_reply_ns"][0] = write.started_ns, write.reply_ns or 0
            row["sdk_codes"][0] = write.return_code if write.return_code is not None else -1
    return rows

class EpisodeRecorder:
    """DexRoam 的采集、待发布、处置三阶段。每轮只有一个写线程和一次保存决定。"""
    def __init__(self, data_dir, *, control_hz, arm_results):
        self.directory, self.episode_id, self.control_hz = Path(data_dir), uuid4().hex, float(control_hz)
        self.arm_results, self.receipt_cursor = arm_results, arm_results.latest_sequence
        self.receipts: dict[int, dict] = {}
        self.ticks: list[np.ndarray] = []
        self.commands: list[tuple[int, CommandSubmission | HandHold, ActionRequest | None]] = []
        self.events: list[tuple[int, int, str]] = []
        self.errors: list[tuple[str, BaseException]] = []
        self.raw: dict = {"status": "pending"}
        self.truncated: str | None = None
        self.lock, self.done = threading.Lock(), threading.Event()
        self.end: dict | None = None
        self.streams: dict = {}
        self.job: Future | None = None
        self.hand = self.staging = None

    @property
    def tick_index(self):
        return len(self.ticks) - 1

    def _collect_receipts(self):
        stop = self.arm_results.latest_sequence  # 只收本轮。下次发布前取上一拍回执，停稳后补齐末拍和晚到的回执。
        for seq in range(self.receipt_cursor + 1, stop + 1):
            reply = self.arm_results.read_sequence(seq)
            if (command_id := reply.pop("command_id")) in self.receipts:
                self.receipts[command_id] = reply
        self.receipt_cursor = stop

    def add_command(self, attempt, *, request=None):
        if isinstance(attempt, CommandSubmission):
            self._collect_receipts()
            self.receipts[attempt.command_id] = {}  # 已登记的指令才接收首次伺服结果。
        self.commands.append((self.tick_index, attempt, request))  # 提交前登记，部分写入也保留同一回执。

    def start(self, streams, metadata, camera_snapshot, hand, episode_index=None):
        require(self.job is None and not self.done.is_set(), "recorder is single-use", RuntimeError)
        self.source = metadata["collection_source"]
        metadata = dict(metadata, episode_id=self.episode_id, hand_enabled=hand is not None)
        metadata.update(rgbd.camera_metadata(camera_snapshot) if camera_snapshot else {})
        self.streams = {k: v for k, v in streams.items() if camera_snapshot or k not in ("camera", "cloud")}
        self.cursor = {
            k: max(1, s.latest_sequence + 1 - (1 if k in ("vr", "cloud") else HISTORY_SAMPLES)) for k, s in self.streams.items()
        }
        if hand:
            self.streams["overcurrent"], self.cursor["overcurrent"] = hand.io.warnings, hand.io.warnings.latest_sequence + 1
            metadata["effective_parameters"] = metadata["effective_parameters"] | hand.tactile_metadata
        self.staging, self.target = reserve(self.directory, episode_index)
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-writer")
        ready: Future = Future()
        try:
            self.job = worker.submit(self._write, metadata, ready)
        except BaseException as exc:
            self.errors.append(("writer_start", exc))
            raise
        finally:
            worker.shutdown(wait=False)
        require(wait((ready, self.job), timeout=10, return_when=FIRST_COMPLETED).done, "Raw writer startup timed out", TimeoutError)
        self.check_accepting()
        if hand:
            hand.on_hold, self.hand = self.add_command, hand

    def _write(self, metadata, ready):
        """只在写线程持有 HDF5 和编码器，先关闭视频再关闭数据文件。"""
        assert self.staging
        with ExitStack() as stack:
            data = stack.enter_context(h5py.File(self.staging / "data.h5", "w"))
            attrs = data.create_group("meta").attrs
            params = json.dumps(metadata["effective_parameters"], allow_nan=False)
            names = {f"{k}_joint_names": json.dumps(v) for k, v in schema.JOINT_NAMES.items()}
            attrs.update(metadata | ACTION_SEMANTICS | names | {"effective_parameters": params})
            attrs.update(schema_version=SCHEMA_VERSION, control_hz=self.control_hz, joint_units="rad",
                         termination_reason="recording_incomplete", hand_tactile_finger_order=schema.TACTILE_FINGER_ORDER,
                         hand_tactile_scale_divisor=TACTILE_SCALE_DIVISOR)
            group, self.datasets = data.create_group("streams"), {}
            for name, stream in self.streams.items():
                dtype = stream.dtype
                if name == "camera":
                    dtype = np.dtype([(k, dtype[k]) for k in dtype.names if k not in ("rgb", "depth")])
                    self._open_camera(stack, self.staging / "rgb.mp4", metadata, group)
                self.datasets[name] = group.create_dataset(name, (0, ), maxshape=(None, ), chunks=(32, ), dtype=dtype)
            ready.set_result(None)
            while not self.done.wait(0.01):
                self._drain()
            if not self.save or self.errors:
                return
            self._drain()
            control = data.create_group("control")
            control["ticks"] = np.asarray(self.ticks, dtype=TICK_DTYPE)
            control["commands"] = command_rows(self.commands, self.receipts)
            control["events"] = np.asarray(self.events, dtype=schema.EVENT_DTYPE)
            if self.truncated:
                attrs["recording_truncated_reason"] = self.truncated
            attrs["termination_reason"] = schema.termination_reason(self.reason, data.filename)

    def _open_camera(self, stack, video_path: Path, metadata, group):
        shape = metadata["camera_depth_height"], metadata["camera_depth_width"]
        self.depth = group.create_dataset("depth", (0, *shape), maxshape=(None, *shape), dtype="u2", chunks=(1, *shape),
                                          shuffle=True, compression="gzip", compression_opts=1)
        self.video = stack.enter_context(av.open(str(video_path), "w", format="mp4"))
        fps = metadata["effective_parameters"]["camera_config"]["fps"]
        self.stream = cast(av.video.stream.VideoStream, self.video.add_stream("libx264rgb", rate=fps))
        self.stream.width, self.stream.height = metadata["camera_color_width"], metadata["camera_color_height"]
        self.stream.pix_fmt, self.stream.options = "rgb24", {"crf": "0", "preset": "ultrafast"}
        self.stream.codec_context.thread_count = 1
        self.stream.time_base = self.stream.codec_context.time_base = rgbd.RGB_TIME_BASE
        self.video.start_encoding()
        stack.callback(lambda: self.video.mux(self.stream.encode(None)))
        self.first_rgb_ns, self.last_color_number = 0, None

    def _append(self, name, rows):
        ds = self.datasets[name]
        start, stop = len(ds), len(ds) + len(rows)
        ds.resize(stop, axis=0)
        if name == "camera":
            self.depth.resize(stop, axis=0)
            self.depth[start:] = rows["depth"]
            for row in rows:
                if row["color_frame_number"] == self.last_color_number:
                    continue
                self.last_color_number, stamp = row["color_frame_number"], int(row["rgb_timestamp_ns"])
                self.first_rgb_ns = self.first_rgb_ns or stamp
                frame = av.VideoFrame.from_ndarray(row["rgb"], format="rgb24")
                frame.pts, frame.time_base = rgbd.rgb_pts(stamp - self.first_rgb_ns), rgbd.RGB_TIME_BASE
                self.video.mux(self.stream.encode(frame))
            rows = rows[list(ds.dtype.names)].astype(ds.dtype)
        ds[start:] = rows

    def check_accepting(self):
        if self.job and self.job.done():
            self.job.result()
        reject_if(self.done.is_set(), "recording closed", RuntimeError)

    def seal(self, failures=()):
        if self.hand:  # 只冻结最后的来源序号，等待操作员决定期间不再接收新样本。
            self.hand.on_hold = None
        with self.lock:
            if self.end is None:
                limits = self._limits()
                self._collect_receipts()
                for event in failures:
                    event.update(self.receipts[event["command_id"]])
                self.end = limits  # 回执读取失败时保持未封存，finish 禁止发布。

    def _limits(self):
        return self.end if self.end is not None else {k: s.latest_sequence for k, s in self.streams.items()}

    def _drain(self):
        with self.lock:
            limits = self._limits()
        for name, last in limits.items():
            while (start := self.cursor[name]) <= last:
                stop = min(last + 1, start + 4) if name == "camera" else last + 1
                self._append(name, self.streams[name].read_range(start, stop))
                self.cursor[name] = stop

    @property
    def writer_timed_out(self):
        return self.job is not None and not self.job.done() and self.done.is_set() and time.monotonic() >= self.deadline

    def finish(self, save, summary, service=None):
        if self.raw["status"] != "pending":
            return True
        if not self.done.is_set():
            self.save, self.reason = save, summary["termination_reason"]
            self.deadline = time.monotonic() + 60
            if self.end is None:
                self.errors.append(("seal", RuntimeError("Raw streams not sealed")))
            self.done.set()
        while self.job and wait([self.job], timeout=SERVICE_POLL_S).not_done:
            if self.writer_timed_out:
                self.errors.append(("writer", TimeoutError("recording writer timeout")))
                break
            if service and not service():
                return False
        if self.job and self.job.done() and (error := self.job.exception()):
            self.errors.append(("writer", error))
        self._finalize_files(summary)
        return True

    def _finalize_files(self, summary):
        stage, rows = self.staging, len(self.ticks) if self.save and not self.errors else 0
        published = sidecar = None
        if stage and rows:
            try:
                write_json(dict(summary, episode_id=self.episode_id), stage / "episode.json")
                original = stage.stat()
                try:
                    publish(stage, self.target)
                finally:
                    # 目录改名后可能立即收到中断。仅当目标就是本轮暂存目录时才登记为已发布。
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
        status = "failed" if self.errors else "not_published"
        if published:
            status = "published"
        self.raw = {"status": status, "path": published, "row_count": rows, "submission_failure_path": sidecar}
        self.raw.update(staging_path=str(stage) if stage and stage.exists() else None, recording_truncated_reason=self.truncated)
        logger.info("Raw %s · %d 拍 · %s", status, rows, published or stage)
