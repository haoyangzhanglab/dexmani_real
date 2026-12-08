"""从已保存的时序事件计算控制周期、调度时延与跟踪误差。"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from itertools import chain
from pathlib import Path

import numpy as np

from dexmani_real.robot.model import ARM_JOINT_SHAPE
from dexmani_real.utils.timing import percentiles_ms, sample_is_fresh


def summarize_control(samples: Iterable[dict]) -> dict:
    io_events = ("hand_feedback", "hand_send")
    durations_ns: dict[str, list[int]] = {event: [] for event in (*io_events, "hand_retarget")}
    failures = dict.fromkeys(durations_ns, 0)
    counts = dict.fromkeys(durations_ns, 0)
    missed_slots = skipped_ticks = 0
    crc_counts = None
    for sample in samples:
        event = sample["event"]
        if event in durations_ns:
            if sample["finished_ns"] is not None:
                durations_ns[event].append(sample["finished_ns"] - sample["timestamp_ns"])
            counts[event] += 1
            failures[event] += not sample["succeeded"]
        elif event == "control_miss":
            missed_slots += sample["slots"]
        elif event == "control_skip":
            skipped_ticks += 1
        elif event == "xhand_crc":
            crc_counts = sample["counts"]
    summary = {
        "control_missed_slots": missed_slots,
        "control_skipped_ticks": skipped_ticks,
        "xhand_session_crc_counts": crc_counts,
    }
    for event in io_events:
        summary[event] = {
            "samples": counts[event],
            **{f"{key}_ms": value for key, value in percentiles_ms(durations_ns[event]).items()},
            "successful_samples": counts[event] - failures[event],
            "failed_samples": failures[event],
        }
    if durations_ns["hand_retarget"]:
        summary["hand_retarget"] = {
            "duration_ms": _milliseconds(durations_ns["hand_retarget"]),
            "failed_samples": failures["hand_retarget"],
        }
    return summary


def summarize_arm_tracking(trace: dict) -> dict:
    """用反馈查询开始前最近完成的成功伺服参考，估计 URDF EEF 跟踪误差。"""
    servo = trace["servo"]["samples"]
    servo_finished_ns = [sample["sdk_finished_ns"] for sample in servo]
    feedback = [sample for sample in trace["feedback"]["samples"] if sample["succeeded"]]
    servo_hz = float(trace["metadata"]["servo_hz"])
    if not np.isfinite(servo_hz) or servo_hz <= 0:
        raise ValueError("trace metadata.servo_hz must be finite and positive")
    # 限制在两个名义伺服周期内，避免用长时间静止前的参考配对。
    max_reference_age_ns = round(2e9 / servo_hz)
    reference_samples, measured_samples, age_ns = [], [], []
    for sample in feedback:
        started_ns = sample["started_ns"]
        index = bisect_right(servo_finished_ns, started_ns) - 1
        if index < 0:
            continue
        reference = servo[index]
        age = started_ns - servo_finished_ns[index]
        if not reference["succeeded"] or age > max_reference_age_ns:
            continue
        reference_samples.append(reference["qpos"])
        measured_samples.append(sample["qpos"])
        age_ns.append(age)

    summary: dict[str, int | float | dict[str, float] | None] = {
        "successful_feedback_samples": len(feedback),
        "matched_feedback_samples": len(age_ns),
        "max_reference_age_ms": max_reference_age_ns / 1e6,
        "reference_age_ms": None,
        "joint_max_abs_deg": None,
        "eef_position_mm": None,
        "eef_orientation_deg": None,
    }
    if not age_ns:
        return summary

    from scipy.spatial.transform import Rotation

    from dexmani_real.geometry.kinematics import ArmFK, eef_poses

    reference_qpos = np.asarray(reference_samples, dtype=np.float64)
    measured_qpos = np.asarray(measured_samples, dtype=np.float64)
    shape = (len(age_ns), *ARM_JOINT_SHAPE)
    for qpos in (reference_qpos, measured_qpos):
        if qpos.shape != shape or not np.isfinite(qpos).all():
            raise ValueError("matched trace samples must contain seven finite joint positions")

    fk = ArmFK()
    reference_poses = eef_poses(reference_qpos, arm_fk=fk)
    measured_poses = eef_poses(measured_qpos, arm_fk=fk)
    relative_rotation = reference_poses[:, :3, :3].transpose(0, 2, 1) @ measured_poses[:, :3, :3]
    errors = {
        "reference_age_ms": np.asarray(age_ns) / 1e6,
        "joint_max_abs_deg": np.rad2deg(np.max(np.abs(reference_qpos - measured_qpos), axis=1)),
        "eef_position_mm": 1e3 * np.linalg.norm(reference_poses[:, :3, 3] - measured_poses[:, :3, 3], axis=1),
        "eef_orientation_deg": np.rad2deg(Rotation.from_matrix(relative_rotation).magnitude()),
    }
    for name, values in errors.items():
        p50, p95 = np.percentile(values, (50, 95))
        summary[name] = {"p50": float(p50), "p95": float(p95), "max": float(values.max())}
    return summary


def _milliseconds(durations_ns: list[int]) -> dict | None:
    return {"samples": len(durations_ns), **percentiles_ms(durations_ns)} if durations_ns else None


def _replay_endpoint(event, feedback, *, max_age_s):
    start_ns = event["timestamp_ns"]
    end_ns = min(event["deadline_ns"], event["finished_ns"])
    sample = next((
        row for row in reversed(feedback)
        if row["started_ns"] >= start_ns and row["finished_ns"] <= end_ns
    ), None)
    result = {
        "raw_row": event["raw_row"],
        "feedback_ns": None,
        "joint_max_abs_deg": None,
        "joint_max_velocity_deg_s": None,
    }
    if sample is not None and sample["succeeded"] and sample_is_fresh(sample["started_ns"], max_age_s, end_ns):
        error = np.asarray(sample["qpos"]) - event["qpos"]
        result.update(
            feedback_ns=sample["started_ns"],
            joint_max_abs_deg=float(np.rad2deg(np.max(np.abs(error)))),
            joint_max_velocity_deg_s=float(np.rad2deg(np.max(np.abs(sample["qvel"])))),
        )
    return result


def _summarize_replay(trace: dict, by_goal: dict[int, list[dict]]) -> dict:
    replay_rows = []
    endpoint = None
    for event in trace["control"]["samples"]:
        if event["event"] == "replay_row":
            stamp = event["arm_published_ns"]
            calls = by_goal.get(stamp, []) if stamp is not None else []
            replay_rows.append({
                "raw_row": event["raw_row"],
                "accepted": event["accepted"],
                "arm_published_ns": stamp,
                "sdk_calls_observed": len(calls),
                "successful_sdk_calls_observed": sum(call["succeeded"] for call in calls),
            })
        elif event["event"] == "replay_endpoint":
            endpoint = _replay_endpoint(
                event, trace["feedback"]["samples"], max_age_s=trace["metadata"]["feedback_max_age_s"],
            )
    return {"rows": replay_rows, "endpoint": endpoint}


def summarize_timing(trace: dict) -> dict:
    """以邮箱发布时间连接主机提交和 xArm 伺服调用。"""
    control = trace["control"]
    servo, feedback = trace["servo"]["samples"], trace["feedback"]["samples"]
    by_goal: dict[int, list[dict]] = defaultdict(list)
    for sample in servo:
        by_goal[sample["goal_published_ns"]].append(sample)

    commands = [row for row in control["samples"] if row["event"] == "command_submit"]
    published = {row["arm_published_ns"] for row in commands if row["arm_published_ns"] is not None}
    ticks = []
    previous_tick = None
    for row in control["samples"]:
        if row["event"] in {"episode_end", "jog_ready"}:
            previous_tick = None
        elif row["event"] in {"control_tick", "replay_row"}:
            if previous_tick is not None:
                ticks.append(row["timestamp_ns"] - previous_tick)
            previous_tick = row["timestamp_ns"]
    matched = published & by_goal.keys()
    servo_dropped = trace["servo"]["dropped"]
    # 保留窗口外的调用可能包括某个目标的首次发送。
    first_retained_ns = servo[0]["sdk_started_ns"] if servo_dropped and servo else 0
    summary = summarize_arm_tracking(trace)
    summary["dispatch"] = {
        "control_period_ms": _milliseconds(ticks),
        "command_submit_ms": _milliseconds([row["finished_ns"] - row["timestamp_ns"] for row in commands]),
        "arm_publications": len(published),
        "arm_publications_unobserved": len(published - matched),
        "servo_calls": len(servo),
        "servo_failures": sum(not sample["succeeded"] for sample in servo),
        "publish_to_first_servo_ms": _milliseconds([
            by_goal[stamp][0]["sdk_started_ns"] - stamp for stamp in matched if stamp >= first_retained_ns
        ]),
        "servo_duration_ms": _milliseconds([row["sdk_finished_ns"] - row["sdk_started_ns"] for row in servo]),
        "servo_lateness_ms": _milliseconds([row["sdk_started_ns"] - row["scheduled_ns"] for row in servo]),
        "feedback_duration_ms": _milliseconds([row["finished_ns"] - row["started_ns"] for row in feedback]),
    }
    summary["dropped"] = {
        "control": control["dropped"],
        "servo": servo_dropped,
        "feedback": trace["feedback"]["dropped"],
        "hand_feedback": trace["hand_feedback"]["dropped"],
    }
    hand_reads = (dict(row, event="hand_feedback") for row in trace["hand_feedback"]["samples"])
    summary.update(summarize_control(chain(control["samples"], hand_reads)))
    if trace["metadata"].get("mode") == "replay":
        summary["replay"] = _summarize_replay(trace, by_goal)
    return summary


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="离线汇总 xArm 调度与跟踪误差、XHand 反馈、提交及重定向时延")
    parser.add_argument("trace", type=Path, help="--timing-output 生成的 JSON 文件")
    args = parser.parse_args()
    with args.trace.open(encoding="utf-8") as source:
        trace = json.load(source)
    print(json.dumps(summarize_timing(trace), indent=2))


if __name__ == "__main__":
    main()
