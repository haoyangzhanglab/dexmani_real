"""仅追溯模型预测与实际提交的对应关系。control_ns 对齐同轮 Raw。"""

from pathlib import Path

from dexmani_real.deploy.scheduler import PredictionRequest, SelectedAction
from dexmani_real.devices.commands import CommandSubmission
from dexmani_real.utils.io import write_json


class PolicyTrace:
    def __init__(self, directory: Path | None, index: int):
        self.path = directory / f"episode_{index:03d}_trace.json" if directory is not None else None
        self.requests: dict[int, dict] = {}
        self.steps: list[dict] = []

    def requested(self, request: PredictionRequest, row) -> None:
        if self.path is None:
            return
        self.requests[request.slot] = {
            "request_slot": request.slot,
            "control_ns": row.control_timestamp_ns,
            "source_ns": request.source_ns,
        }

    def predicted(self, request: PredictionRequest, inference_ns: int, actions) -> None:
        if item := self.requests.get(request.slot):
            item["inference_ns"] = inference_ns
            item["prediction"] = actions

    def submitted(self, submission: CommandSubmission, slot: int, row, selected: SelectedAction | None = None) -> None:
        if self.path is None:
            return
        published, reply = submission.action_timing
        self.steps.append(
            {
                "slot": slot,
                "command_id": submission.command_id,
                "control_ns": row.control_timestamp_ns,
                "request_slot": selected.request.slot if selected else None,
                "action_index": selected.action_index if selected else None,
                "arm_published_ns": published,
                "hand_sdk_reply_ns": reply,
            }
        )

    def finish(self, receipts: dict[int, dict]) -> str | None:
        if self.path is None or not (self.requests or self.steps):
            return None
        for item in self.requests.values():
            if "prediction" in item:
                item["prediction"] = item["prediction"].tolist()
        for step in self.steps:
            step.update(receipts.get(step["command_id"], {}))
        write_json({"requests": list(self.requests.values()), "steps": self.steps}, self.path)
        return self.path.name
