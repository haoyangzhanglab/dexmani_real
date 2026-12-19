"""只在指定输出目录时记录推理与提交。control_ns 对齐同轮 Raw。"""

from dataclasses import asdict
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

    def requested(self, request: PredictionRequest, row, sources: dict[str, int]) -> None:
        """记录本次预测实际使用的最新一拍，历史窗口不重复展开。"""
        if self.path is None:
            return
        item = {
            "request_slot": request.slot,
            "control_ns": row.control_timestamp_ns,
            "observation_ns": row.observation_timestamp_ns,
            "source_ns": request.source_ns,
            "sources": sources,
            "handoff_slot": request.handoff_slot,
            "first_by_ns": request.first_by_ns,
        }
        if frame := row.cloud or row.camera:
            item["camera_sequence"] = frame["sequence_id"]
        self.requests[request.slot] = item

    def predicted(self, request: PredictionRequest, inference_ns: int) -> None:
        if item := self.requests.get(request.slot):
            item["inference_ns"] = inference_ns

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
        if len(submission.hand_writes) > 1:
            self.steps[-1]["hand_writes"] = [asdict(write) for write in submission.hand_writes]

    def finish(self, result: RolloutResult, arm_takes: dict[int, int]) -> None:
        if self.path is None or result.discard_requested or not (self.requests or self.steps):
            return
        for step in self.steps:
            step["arm_taken_ns"] = arm_takes.get(step["arm_published_ns"])
        write_json({"requests": list(self.requests.values()), "steps": self.steps}, self.path)
        result.trace_path = self.path.name
