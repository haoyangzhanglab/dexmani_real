"""每轮汇总延迟。启用输出时，用 control_ns 将实际提交及其预测输入关联到 Raw。"""

from itertools import pairwise
from pathlib import Path

from dexmani_real.deploy.results import RolloutResult, latency_ms
from dexmani_real.deploy.scheduler import PredictionRequest, SelectedAction
from dexmani_real.devices.commands import CommandSubmission
from dexmani_real.utils.io import write_json


class PolicyTrace:
    def __init__(self, directory: Path | None, index: int):
        self.path = directory / f"episode_{index:03d}_trace.json" if directory is not None else None
        self.requests: dict[int, dict] = {}
        self.steps: list[dict] = []
        self.inference_ns: list[int] = []
        self.first_action_ns: dict[int, int] = {}
        self.submitted_ns: list[int] = []
        self.confirmation_ns: list[int] = []

    def requested(self, request: PredictionRequest, inputs, rows) -> None:
        if self.path is None:
            return
        history = []
        for row in rows:
            item = {"control_ns": row.control_timestamp_ns, "source_ns": inputs.source_times(row)}
            if row.camera is not None:
                item["rgb_sequence"] = int(row.camera["sequence_id"])
            if row.cloud is not None:
                item["cloud_camera_sequence"] = int(row.cloud["source_camera_sequence"])
            for channel in inputs.features.tactile_fields.values():
                item[f"{channel}_finger_ns"] = row.hand[f"tactile_{channel}_timestamp_ns"][0].tolist()
            history.append(item)
        self.requests[request.slot] = {
            "request_slot": request.slot,
            "handoff_slot": request.handoff_slot,
            "first_by_ns": request.first_by_ns,
            "deadline_ns": request.deadline_ns,
            "delay_steps": request.delay_steps,
            "history": history,
            "pad_left": inputs.info.n_obs_steps - len(rows),
        }

    def submitted(
        self, submission: CommandSubmission, slot: int, control_ns: int, selected: SelectedAction | None = None
    ) -> None:
        published, reply = submission.action_timing
        confirmed = submission.hand_confirmed_ns
        assert confirmed is not None
        self.confirmation_ns.append(confirmed - published)
        if selected is not None:
            request = selected.request
            self.submitted_ns.append(reply)
            self.first_action_ns.setdefault(request.slot, reply - request.source_ns)
        if self.path is not None:
            self.steps.append(
                {
                    "slot": slot,
                    "control_ns": control_ns,
                    "request_slot": selected.request.slot if selected else None,
                    "action_index": selected.action_index if selected else None,
                    "arm_published_ns": published,
                    "hand_sdk_reply_ns": reply,
                    "hand_confirmed_ns": confirmed,
                    "submit_by_ns": submission.hand_deadline_ns,
                }
            )

    def finish(self, result: RolloutResult, arm_takes: dict[int, int]) -> None:
        if result.duration_s > 0:
            result.policy_submission_hz = result.policy_submissions / result.duration_s
        result.inference_ms = {"count": len(self.inference_ns), **latency_ms(self.inference_ns)}
        result.first_action_ms = latency_ms(list(self.first_action_ns.values()))
        result.publication_to_confirmation_ms = latency_ms(self.confirmation_ns)
        result.submission_interval_ms = latency_ms([b - a for a, b in pairwise(self.submitted_ns)])
        if self.path is None or result.discard_requested or not self.steps:
            return
        for step in self.steps:
            step["arm_taken_ns"] = arm_takes.get(step["arm_published_ns"])
        requests = [self.requests[slot] for slot in self.first_action_ns]
        write_json({"requests": requests, "steps": self.steps}, self.path)
        result.trace_path = self.path.name
