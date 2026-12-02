import argparse
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from dexmani_real.cli_args import duration_budget
from dexmani_real.config import real
from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.deployment import (
    DEFAULT_MAX_DURATION_S,
    DEFAULT_NUM_EPISODES,
    POLICY_RUNTIME_SECTIONS,
)
from dexmani_real.deployment import cli
from dexmani_real.runtime.lifecycle import BackgroundShutdownTimeout
from scripts import run_policy, run_policy_with_dagger


@pytest.mark.parametrize(("script", "extra", "unsupported"), [
    (run_policy, {"record_raw": False}, ["--vr-transform", "vr.json"]),
    (run_policy_with_dagger, {"vr_transform": VR_TRANSFORM_PATH}, ["--record-raw"]),
])
def test_parser_defaults_and_mode_options(script, extra, unsupported):
    parser = script.build_parser()
    assert vars(parser.parse_args([])) == {
        "policy": None, "config": None, "num_episodes": DEFAULT_NUM_EPISODES,
        "max_duration_s": DEFAULT_MAX_DURATION_S, "output": None, "camera_calibration": None,
        "task_dir": None, "weights": None, "inference_steps": None, "seed": 0, "device": "cuda:0",
        "print_config": False, **extra,
    }
    with pytest.raises(SystemExit) as caught:
        parser.parse_args(["checkpoint", *unsupported])
    assert caught.value.code == 2


def test_unknown_mode():
    with pytest.raises(ValueError, match="Unknown policy mode 'unknown'"):
        cli.run_mode("unknown", ["--print-config"])


@pytest.mark.parametrize(("flag", "value"), [
    ("--num-episodes", "0"), ("--num-episodes", "-1"), ("--num-episodes", "none"),
    ("--inference-steps", "0"), ("--inference-steps", "-1"), ("--seed", "-1"),
])
def test_invalid_integer_option(flag, value):
    with pytest.raises(SystemExit) as caught:
        cli.run_mode("eval", ["--print-config", flag, value])
    assert caught.value.code == 2


@pytest.mark.parametrize("raw", ["0", "-0.1", "nan", "Infinity", "-Infinity", "invalid"])
def test_invalid_duration(raw):
    with pytest.raises(argparse.ArgumentTypeError, match="duration"):
        duration_budget(raw)
    with pytest.raises(SystemExit) as caught:
        cli.run_mode("dagger", ["--print-config", f"--max-duration={raw}"])
    assert caught.value.code == 2


def test_unlimited_duration():
    assert cli.build_mode_parser("eval").parse_args(["--max-duration", "NoNe"]).max_duration_s is None


@pytest.mark.parametrize(("script", "additional_sections"), [
    (run_policy, ()), (run_policy_with_dagger, ("teleop", "vr", "hand_retargeting")),
])
def test_print_config_loads_only_declared_sections(monkeypatch, script, additional_sections):
    runtime = real.RealConfig()
    loader = Mock(return_value=runtime)
    output = Mock()
    monkeypatch.setattr(real, "load_config", loader)
    monkeypatch.setattr(cli, "pprint", output)
    create_session = Mock(side_effect=AssertionError("print-config must skip deployment startup"))
    monkeypatch.setattr(cli, "_create_session", create_session)

    assert script.main(["--config", "experiment.py", "--print-config"]) == 0
    loader.assert_called_once_with(Path("experiment.py"))
    sections = (*POLICY_RUNTIME_SECTIONS, *additional_sections)
    output.assert_called_once_with({name: getattr(runtime, name) for name in sections}, sort_dicts=False)
    assert tuple(output.call_args.args[0]) == sections
    create_session.assert_not_called()


@pytest.mark.parametrize(("script", "constructor", "options", "extra_kwargs"), [
    (run_policy, "dexmani_real.deployment.session.PolicySession", ["--record-raw"], {"record_raw": True}),
    (run_policy_with_dagger, "dexmani_real.deployment.dagger.DaggerPolicySession",
     ["--vr-transform", "vr.json"], {"vr_transform_path": Path("vr.json")}),
])
def test_session_arguments_and_exit_code(monkeypatch, script, constructor, options, extra_kwargs):
    runtime = real.RealConfig()
    loader = Mock(return_value=runtime)
    monkeypatch.setattr(real, "load_config", loader)
    factory = Mock()
    monkeypatch.setattr(constructor, factory)
    if script is run_policy:
        monkeypatch.setitem(sys.modules, "dexmani_real.deployment.dagger", None)
    factory.return_value.run.return_value = 7
    result = script.main([
        "trained.pt", "--config", "experiment.py", "--num-episodes", "3", "--max-duration", "1.5",
        "--output", "results", "--camera-calibration", "camera.json", "--task-dir", "assets",
        "--weights", "raw", "--inference-steps", "4", "--seed", "2", "--device", "cpu", *options,
    ])
    loader.assert_called_once_with(Path("experiment.py"))
    factory.assert_called_once_with(
        runtime, "trained.pt", num_episodes=3, max_duration_s=1.5, output_root=Path("results"),
        camera_calibration_path=Path("camera.json"), task_dir=Path("assets"),
        weights="raw", inference_steps=4, seed=2, device="cpu", **extra_kwargs,
    )
    factory.return_value.run.assert_called_once_with()
    assert result == 7


@pytest.mark.parametrize(("mode", "options", "record_raw", "output"), [
    ("eval", [], False, None),
    ("eval", ["--record-raw"], True, Path.cwd() / "rollouts"),
    ("eval", ["--output", "results"], False, Path("results")),
    ("dagger", [], True, Path.cwd() / "rollouts"),
])
def test_session_output_defaults(mode, options, record_raw, output):
    args = cli.build_mode_parser(mode).parse_args(["trained.pt", *options])
    session = cli._create_session(mode, args, real.RealConfig())
    assert session.record_raw is record_raw
    assert session.output_root == output


@pytest.mark.parametrize("script", [run_policy, run_policy_with_dagger])
@pytest.mark.parametrize(("options", "code", "expected_text"), [
    (["--help"], 0, "Policy inference"),
    (["--print-config"], 0, "'execution':"),
    ([], 2, "POLICY is required unless --print-config is used"),
])
def test_script_invocation(script, options, code, expected_text):
    result = subprocess.run(
        [sys.executable, script.__file__, *options], capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == code, result.stderr
    assert expected_text in (result.stderr if code else result.stdout)


def test_entrypoint_exits_on_background_shutdown_timeout(monkeypatch):
    monkeypatch.setattr(cli, "run_mode", Mock(side_effect=BackgroundShutdownTimeout("still active")))
    exit_process = Mock()
    monkeypatch.setattr(os, "_exit", exit_process)
    cli.entrypoint("eval")
    exit_process.assert_called_once_with(1)


@pytest.mark.parametrize("script", [run_policy, run_policy_with_dagger])
def test_imported_main_propagates_shutdown_timeout(monkeypatch, script):
    session = Mock()
    session.run.side_effect = BackgroundShutdownTimeout("still active")
    monkeypatch.setattr(cli, "_create_session", Mock(return_value=session))
    exit_process = Mock()
    monkeypatch.setattr(os, "_exit", exit_process)
    with pytest.raises(BackgroundShutdownTimeout):
        script.main(["trained.pt"])
    exit_process.assert_not_called()
