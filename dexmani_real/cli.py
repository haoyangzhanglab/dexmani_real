"""各实验脚本共用的参数解析。预览先于可选 SDK 导入、设备初始化和目录创建。"""

import argparse
import os
from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import TIMEOUT_MAX

import yaml
from pydantic_core import to_jsonable_python

from dexmani_real.configs.real import DEFAULT_TASK_NAME, load_session_config
from dexmani_real.paths import CAMERAS_PATH, VR_TRANSFORM_PATH
from dexmani_real.ui.cli import run_session_cli
from dexmani_real.utils.log import configure_logging

POLICY = ("run_policy", "run_policy_with_dagger")
SESSION_SOURCE = {
    "collect_teleop": "teleop",
    "run_policy": "policy_rollout",
    "run_policy_with_dagger": "dagger_intervention",
}


def parser_for(name, description):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    add = parser.add_argument
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--print-config", action="store_true", help="仅输出配置，不访问设备")
    add("--config", type=Path)
    if name in SESSION_SOURCE:
        parser.set_defaults(source=SESSION_SOURCE[name])
        add("--record-rgbd", action=argparse.BooleanOptionalAction, default=True)
        add("--camera-calibration", dest="camera_calibration_path", type=Path)
        add(
            "--max-duration",
            dest="max_duration_s",
            default=argparse.SUPPRESS,
            type=lambda v: None if name in POLICY and v.lower() == "none" else float(v),
        )
        if name != "run_policy":
            add("--vr-transform", type=Path, default=VR_TRANSFORM_PATH)
    if name in POLICY:
        modes.add_argument("--check", action="store_true", help="加载检查点并预检，跳过设备与推理")
        add("policy", nargs="?", help="仅使用可信的模型文件或训练目录")
        for flag in ("--num-episodes", "--action-steps", "--seed"):
            add(flag, type=int, default=argparse.SUPPRESS)
        add("--device", default=argparse.SUPPRESS)
        add("--inference-steps", type=int)
        add("--task-dir", type=Path)
        add("--output", type=Path, dest="output_root")
        if name == "run_policy":
            add("--record-raw", dest="record", action="store_true")
        else:
            parser.set_defaults(record=True)
        add("--weights", choices=("ema", "raw"))
        add("--sampler", choices=("ddim", "ddpm"))
        add("--timestep-spacing", choices=("leading", "trailing"))
        add("--inference-init", choices=("zeros", "gaussian"))
        add("--compile-mode", choices=("default", "reduce-overhead"))
    elif name == "collect_teleop":
        add("task_name", nargs="?", default=DEFAULT_TASK_NAME)
        add("--record", action=argparse.BooleanOptionalAction, default=True, help="关闭录制仍控制真机")
        add("--episodes-dir", default="episodes")
    elif name == "export_zarr":
        from dexmani_real.datasets.training import zarr_dataset as fields

        add("input_root", type=Path, nargs="?")
        add("--session", dest="sessions", action="append", nargs=2, default=[], metavar=("NAME", "DIR"))
        add("--output", type=Path)
        add("--holdout", type=Path)
        add("--supervision", choices=fields.SUPERVISION_SOURCES, default="human")
        add("--reviewed-prefix", action="append", nargs=2, default=[], metavar=("ID", "STOP"))
        add("--strict-missing", action="store_true")
        add("--repaired-hoi", action="store_true")
        field = parser.add_mutually_exclusive_group().add_argument
        field("--preset", choices=fields.FIELD_PRESETS)
        field("--fields", choices=fields.FEATURE_FIELDS, nargs="+")
        select = parser.add_mutually_exclusive_group().add_argument
        select("--include", action="append")
        select("--exclude", action="append", default=[])
    elif name == "replay_episode":
        modes.add_argument("--check", action="store_true", help="仅审查轨迹（默认）")
        modes.add_argument("--execute", action="store_true", help="驱动真机回放")
        add("episode", nargs="?")
        add("--segment", type=int)
        add("--rows", nargs=2, type=int, metavar=("START", "STOP"))
    elif name == "visualize_episode":
        add("episode", nargs="?", type=Path)
        add("--info", action="store_true")
        add("--max-frames", type=int)
        add("--aligned", action="store_true")
        add("--point-cloud", action=argparse.BooleanOptionalAction, default=True)
        add("--no-hoi", action="store_false", dest="hoi")
    elif name == "keyboard_jog":
        add("--no-hand", action="store_true")
    elif name == "calibrate_camera":
        add("--output", type=Path, default=CAMERAS_PATH)
    elif name == "calibrate_vr_heading":
        add("--duration", type=float)
        add("--port", type=int)
        add("--ref", choices=("wrist", "head"), default="head")
        add("--output", type=Path, default=VR_TRANSFORM_PATH)
    elif name in ("calibrate_table_plane", "view_realsense"):
        add("--camera-calibration", type=Path)
        if name == "view_realsense":
            add("--cloud", choices=("raw", "processed"))
    elif name == "check_xhand":
        from dexmani_real.kinematics.robot_model import XHAND_DISTAL_JOINT_IDS

        add("--move", action="store_true", help="驱动真机执行手势序列")
        add("--finger-id", type=int, choices=XHAND_DISTAL_JOINT_IDS)
    elif name in ("prepare_task", "sample_template", "annotate_episodes", "generate_hand_template"):
        if name != "prepare_task":
            add("--overwrite", action="store_true", help="替换已有结果")
        if name == "generate_hand_template":
            add("--num-points", type=int)
            add("--output-dir", type=Path)
        else:
            add("--task-dir", type=Path)
        if name == "annotate_episodes":
            add("input_root", type=Path, nargs="?")
            add("--repair-gaps", action="store_true")
    else:
        raise ValueError(name)
    return parser


def main(name, description=None, argv=None):
    parser = parser_for(name, description)
    opts = vars(parser.parse_args(argv))
    preview = opts.pop("print_config")
    try:
        cfg = load_session_config(opts)
        if name in SESSION_SOURCE:
            opts["record_rgbd"] = opts["record"] and opts["record_rgbd"]
        if opts.pop("no_hand", False):
            cfg = replace(cfg, hand=replace(cfg.hand, enabled=False))
        if name == "calibrate_vr_heading":
            vr, heading = cfg.vr, cfg.calibration.vr_heading
            if (duration := opts.pop("duration")) is not None:
                heading = replace(heading, duration_s=duration)
            if (port := opts.pop("port")) is not None:
                vr = replace(vr, port=port)
            if max(heading.duration_s + heading.prepare_s, heading.tracking_timeout_s) > TIMEOUT_MAX:
                parser.error("VR calibration exceeds host timer range")
            cfg = replace(cfg, vr=vr, calibration=replace(cfg.calibration, vr_heading=heading))
        if name == "generate_hand_template":
            if (points := opts.pop("num_points")) is not None:
                cfg = replace(cfg, hand_num_points=points)
            if (directory := opts.pop("output_dir")) is not None:
                cfg = replace(cfg, environment=replace(cfg.environment, hand_template_dir=str(directory)))
        if name == "export_zarr":
            from dexmani_real.datasets.training.zarr_dataset import resolve_fields

            reviewed = {}
            for source, stop in opts.pop("reviewed_prefix"):
                if source in reviewed or int(stop) < 1:
                    parser.error("每个来源仅可指定一个正整数 STOP")
                reviewed[source] = int(stop)
            opts["reviewed_prefixes"] = reviewed
            if preview:
                spec = resolve_fields(
                    opts["fields"], preset=opts["preset"], repaired_hoi=opts["repaired_hoi"], reviewed_prefixes=reviewed
                )
                opts["fields"] = spec.names
        if preview:
            print(
                yaml.safe_dump(
                    {"session": to_jsonable_python(opts), **to_jsonable_python(cfg)},
                    sort_keys=False,
                    allow_unicode=True,
                ),
                end="",
            )
            return 0
        if name in POLICY and not opts["policy"]:
            parser.error("需要指定策略检查点")
        if name in ("prepare_task", "sample_template", "annotate_episodes") and opts["task_dir"] is None:
            parser.error("需要 --task-dir")
        if "episode" in opts and not opts["episode"]:
            parser.error("需要指定 Raw 目录")
        if "input_root" in opts and not (opts["input_root"] or opts.get("sessions")):
            parser.error("缺少数据来源")
        configure_logging()
        return execute(name, cfg, opts) or 0
    except (ImportError, OSError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
        parser.error(str(exc))


def execute(name, cfg, opts):
    if name in SESSION_SOURCE:
        from dexmani_real.experiments.session import ExperimentSession

        check = opts.pop("check", False)
        session = ExperimentSession(cfg, **opts)
        return session.check_policy() if check else run_session_cli(session.run)
    if name == "replay_episode":
        from dexmani_real.experiments.replay import ReplaySession, load_replay_trajectory

        episode = opts.pop("episode")
        opts.pop("check")
        if not opts.pop("execute"):
            load_replay_trajectory(episode, cfg, review=True, **opts)
            return
        return run_session_cli(ReplaySession(cfg, episode, **opts).run)
    if name == "export_zarr":
        from dexmani_real.datasets.training.export import export_zarr

        output = opts.pop("output")
        if output is None:
            root = Path(os.path.abspath((opts["input_root"] or Path(opts["sessions"][0][1])).expanduser()))
            task = root.parent if (root / "data.h5").is_file() else root
            if not task.name:
                raise ValueError("input_root must name a task directory")
            output = Path("datasets") / f"{task.name}.zarr"
        export_zarr(runtime=cfg, output_path=output, **opts)
    elif name == "visualize_episode":
        from dexmani_real.datasets.raw.reader import RawEpisodeReader

        info = opts.pop("info")
        with RawEpisodeReader(opts.pop("episode"), tactile=() if info else ("aggregate",)) as reader:
            if info:
                from dexmani_real.datasets.inspect_episode import print_episode_info

                return print_episode_info(reader, hoi=opts["hoi"])
            os.environ.setdefault("RUST_LOG", "error")
            from dexmani_real.ui.episode import show_episode

            show_episode(reader, cfg, **opts)
    elif name == "keyboard_jog":
        from dexmani_real.teleoperators.keyboard import KeyboardTeleoperator

        return run_session_cli(KeyboardTeleoperator(cfg).run)
    elif name == "check_xhand":
        from dexmani_real.robots.xhand.check import check_xhand

        return run_session_cli(partial(check_xhand, cfg.hand, cfg.hand_check, **opts), defer_sigint=True)
    elif name == "calibrate_camera":
        from dexmani_real.calibration.camera.session import CameraCalibrator

        return run_session_cli(CameraCalibrator(cfg, output_path=opts["output"]).run)
    elif name == "calibrate_vr_heading":
        from dexmani_real.calibration.vr_heading import calibrate_heading

        return calibrate_heading(cfg.vr, cfg.calibration.vr_heading, **opts)
    elif name == "calibrate_table_plane":
        from dexmani_real.calibration.table_plane import calibrate_table

        calibrate_table(cfg, **opts)
    elif name == "view_realsense":
        from dexmani_real.cameras.realsense import RealSenseCamera
        from dexmani_real.ui.image import ImageViewer
        from dexmani_real.ui.realsense import RealSenseViewer

        camera = RealSenseCamera(cfg.camera, prioritize_fps=False)
        with camera.stream(), closing(ImageViewer("RealSense | P=cloud S=raw/processed Q/Esc=quit")) as viewer:
            RealSenseViewer(camera, cfg, calibration_path=opts["camera_calibration"], cloud=opts["cloud"]).capture(
                viewer
            )
    elif name == "annotate_episodes":
        from dexmani_real.datasets.annotate_hoi import annotate_episodes
        from dexmani_real.datasets.raw.recorder import discover_episode_dirs

        annotate_episodes(discover_episode_dirs(opts.pop("input_root")), opts.pop("task_dir"), cfg, **opts)
    elif name == "generate_hand_template":
        from dexmani_real.observations.point_cloud import generate_hand_template

        print(generate_hand_template(cfg, **opts))
    else:
        from dexmani_real.object_tracking.reconstruction import prepare_task, sample_object_template

        if name == "prepare_task":
            prepare_task(opts["task_dir"])
        elif name == "sample_template":
            print(sample_object_template(opts.pop("task_dir"), sampling=cfg.template_sampling, **opts))
