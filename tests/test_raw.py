"""从设备回执到回放、训练样本和拒绝原因的离线回归。"""

import json

import h5py
import numpy as np
import pytest

from dexmani_real.configs.real import RealConfig
from dexmani_real.dataprocess.export_zarr import ZarrExporter
from dexmani_real.devices.hand.feedback import COMMUNICATION_CRC_ERROR_CODE
from dexmani_real.perception.features import ACTION_SEMANTICS
from dexmani_real.replay import load_trajectory
from dexmani_real.storage import schema
from dexmani_real.storage.hdf5_reader import RawReader


@pytest.fixture
def episode(tmp_path):
    path = tmp_path / "episode_1"
    path.mkdir()
    runtime = RealConfig()
    seq = np.arange(1, 7)
    t = 1_000_000_000 + seq * 62_500_000
    ticks = np.zeros(len(t), schema.TICK_DTYPE)
    ticks["control_ns"], ticks["cutoff_ns"] = t, t + 1000
    ticks["arm_sequence"] = ticks["hand_sequence"] = seq
    commands = np.zeros(len(t), schema.COMMAND_DTYPE)
    commands["command_id"], commands["tick"] = seq, seq - 1
    commands["source"], commands["stage"], commands["kind"] = b"expert", b"complete", b"new"
    commands["kind"][1] = b"resend"
    commands["source"][-1] = b"policy"
    commands["arm_target"], commands["hand_target"] = runtime.arm.home_qpos, runtime.hand.home_qpos_rad
    commands["attempt_ns"], commands["arm_published_ns"] = t + 2000, t + 3000
    commands["arm_taken_ns"], commands["servo_started_ns"] = t + 10000, t + 11000
    commands["servo_returned_ns"], commands["servo_ok"] = t + 22000, True
    commands["submit_by_ns"], commands["arm_expires_ns"] = t + 62_000_000, t + 200_000_000
    commands["sdk_started_ns"][:, 0], commands["sdk_reply_ns"][:, 0] = t + 4000, t + 8000
    commands["sdk_codes"], commands["hand_confirmed_ns"] = (0, -1), t + 9000
    commands["sdk_codes"][2] = (COMMUNICATION_CRC_ERROR_CODE, 0)
    commands["sdk_started_ns"][2, 1], commands["sdk_reply_ns"][2, 1] = t[2] + 8000, t[2] + 9000
    commands["hand_confirmed_ns"][3] = commands["submit_by_ns"][3]
    with h5py.File(path / "data.h5", "w") as f:
        meta = f.create_group("meta").attrs
        meta.update(
            ACTION_SEMANTICS,
            episode_id="demo",
            task_label="test",
            control_hz=16,
            termination_reason="operator",
            hand_enabled=True,
            joint_units="rad",
            collection_source="dagger_intervention",
            effective_parameters=json.dumps({"arm": {"feedback_hz": runtime.arm.feedback_hz}}),
        )
        f["control/ticks"], f["control/commands"] = ticks, commands
        f["control/events"] = np.zeros(0, schema.EVENT_DTYPE)
        for device, names in schema.JOINT_NAMES.items():
            meta[f"{device}_joint_names"] = json.dumps(names)
            rows = np.zeros(
                len(seq),
                [
                    ("sequence", "i8"),
                    ("timestamp_ns", "i8"),
                    ("available_ns", "i8"),
                    ("qpos", "f8", len(names)),
                    ("overcurrent", "?"),
                    ("overcurrent_joint_mask", "?", 12),
                ],
            )
            rows["sequence"], rows["timestamp_ns"], rows["available_ns"] = seq, t - 100, t - 50
            rows["qpos"] = commands[device + "_target"]
            f[f"streams/{device}"] = rows
    (path / "episode.json").write_text(
        json.dumps(
            {"episode_id": "demo", "termination_reason": "operator", "error_stages": [], "submission_failures": []}
        )
    )
    return path


def test_replay_boundaries(episode):
    with RawReader(episode) as reader:
        assert reader.rejection.tolist() == ["", "", "", "hand_unconfirmed", "", ""]
    runtime = RealConfig()
    assert len(load_trajectory(episode, runtime, segment=0).targets) == 3
    assert load_trajectory(episode, runtime, rows=(4, 5)).raw_start_row == 4
    for rows in [(2, 4), (4, 6), (1, 1)]:
        with pytest.raises(ValueError, match="cannot cross"):
            load_trajectory(episode, runtime, rows=rows)


def test_raw_ranges_split_on_generation_owner_and_exclusion(episode):
    with RawReader(episode) as reader:
        reader.ticks["generation"][2:] = 1
        assert reader.replay_ranges == [[0, 2], [2, 3], [4, 5], [5, 6]]
        assert reader.selected_ranges(np.ones(6, dtype=bool)) == [[0, 2], [2, 5], [5, 6]]
        assert reader.selected_ranges(np.zeros(6, dtype=bool)) == []


def test_receipt_failure_priority(episode):
    with RawReader(episode) as reader:
        c = reader.commands
        c["sdk_started_ns"][0, 0] = 0
        c["sdk_started_ns"][1, 1] = 1
        c["sdk_started_ns"][2, 1] -= 1
        c["overcurrent"][3:] = True
        c["servo_ok"][4:] = False
        c["stage"][5] = b"hand_failed"
        assert reader.rejection.tolist() == ["hand_unconfirmed"] * 3 + ["overcurrent", "arm_unconfirmed", "hand_failed"]


@pytest.mark.parametrize(
    "fields,supervision",
    [(("joint_state",), "human"), (("joint_state",), "policy"), (("joint_state", "action"), "human")],
)
def test_expert_selection_and_failure_prefix(episode, fields, supervision):
    prefixes: dict[str, int] = {}

    def new_exporter(name):
        return ZarrExporter(
            episode.parent / name,
            fields,
            RealConfig(),
            supervision=supervision,
            reviewed_prefixes=prefixes,
            strict_missing=True,
            repaired_hoi=False,
        )

    exporter = new_exporter("out")
    assert exporter.append("demo", episode, set())
    assert exporter.segments == [("demo", 0, 1), ("demo", 2, 3), ("demo", 4, 5)]
    assert exporter.sources["demo"]["expert_ratio"] == 0.5
    assert exporter.sources["demo"]["rejections"] == {"resend": 1, "hand_unconfirmed": 1, "other_owner": 1}
    if "action" in fields:
        np.testing.assert_allclose(exporter.arrays["action"][:], exporter.arrays["joint_state"][:])
    report = episode / "episode.json"
    report.write_text(json.dumps(dict(json.loads(report.read_text()), submission_failures=[{"tick": 2}])))
    exporter = new_exporter("prefix")
    prefixes["demo"] = 3
    with pytest.raises(schema.RawDataError, match="crosses"):
        exporter.append("demo", episode, set())
    prefixes["demo"] = 2
    assert exporter.append("demo", episode, set())
    assert exporter.sources["demo"]["rejections"] == {"resend": 1, "outside_prefix": 4}
