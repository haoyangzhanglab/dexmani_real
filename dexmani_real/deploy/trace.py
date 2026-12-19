"""只在指定输出目录时记录推理与提交。control_ns 对齐同轮 Raw。"""

from pathlib import Path

from dexmani_real.deploy.results import RolloutResult
from dexmani_real.deploy.scheduler import PredictionRequest, SelectedAction
from dexmani_real.devices.commands import CommandSubmission
from dexmani_real.utils.io import write_json


class PolicyTrace:
    def __init__(self, directory: Path | None, index: int):
        self.path = directory / f"episode_{index:03d}_trace.json" if directory is not None else None
        self.requests: dict[int, dict] = {}
        self.steps: list[dict] = []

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
            "source_ns": request.source_ns,
            "handoff_slot": request.handoff_slot,
            "first_by_ns": request.first_by_ns,
            "deadline_ns": request.deadline_ns,
            "delay_steps": request.delay_steps,
            "history": history,
            "pad_left": inputs.info.n_obs_steps - len(rows),
        }

    def predicted(self, request: PredictionRequest, finished_ns: int, duration_ns: int) -> None:
        if item := self.requests.get(request.slot):
            item.update(finished_ns=finished_ns, inference_ns=duration_ns)

    def submitted(
        self, submission: CommandSubmission, slot: int, control_ns: int, selected: SelectedAction | None = None
    ) -> None:
        if self.path is None:
            return
        published, reply = submission.action_timing
        self.steps.append(
            {
                "slot": slot,
                "control_ns": control_ns,
                "request_slot": selected.request.slot if selected else None,
                "action_index": selected.action_index if selected else None,
                "arm_published_ns": published,
                "hand_sdk_start_ns": submission.hand_writes[-1].started_ns,
                "hand_sdk_reply_ns": reply,
                "hand_confirmed_ns": submission.hand_confirmed_ns,
                "submit_by_ns": submission.submit_by_ns,
            }
        )

    def finish(self, result: RolloutResult, arm_takes: dict[int, int]) -> None:
        if self.path is None or result.discard_requested or not (self.requests or self.steps):
            return
        for step in self.steps:
            step["arm_taken_ns"] = arm_takes.get(step["arm_published_ns"])
        write_json({"requests": list(self.requests.values()), "steps": self.steps}, self.path)
        result.trace_path = self.path.name
