"""采集实时 VR 位姿并保存对齐角度。"""

import sys
from dataclasses import replace
from pathlib import Path
from threading import TIMEOUT_MAX

import numpy as np

from dexmani_real.calibration.vr_heading import capture_headings, estimate_heading, save_vr_transform
from dexmani_real.paths import VR_TRANSFORM_PATH
from dexmani_real.ui import cli
from dexmani_real.ui.audio import play_wav
from dexmani_real.utils.log import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = cli.experiment_parser("标定 VR 前向与机器人基座 +X 轴之间的水平夹角")
    parser.add_argument("--duration", type=float, help="覆盖 calibration.vr_heading.duration_s")
    parser.add_argument("--port", type=int, help="覆盖 vr.port")
    parser.add_argument(
        "--ref", choices=("wrist", "head"), default="head", help="head 面朝机器人 +X，wrist 伸直右臂指向机器人 +X"
    )
    parser.add_argument("--output", type=Path, default=VR_TRANSFORM_PATH, help="标定 JSON 路径（默认 %(default)s）")
    runtime, args = cli.parse_experiment(parser, argv)

    try:
        vr_config = runtime.vr
        config = runtime.calibration.vr_heading
        if args.duration is not None:
            config = replace(config, duration_s=args.duration)
        if args.port is not None:
            vr_config = replace(vr_config, port=args.port)
        vr_config.validate()
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if max(config.duration_s + config.prepare_s, config.tracking_timeout_s) > TIMEOUT_MAX:
        parser.error("VR calibration duration exceeds the host timer range")
    if args.print_config:
        runtime = replace(runtime, vr=vr_config, calibration=replace(runtime.calibration, vr_heading=config))
        cli.print_config(runtime, {"ref": args.ref, "output": args.output}, ("vr", "calibration.vr_heading"))
        return 0

    configure_logging()
    target = "Head Pose，面朝" if args.ref == "head" else "右手跟踪，伸直右臂指向"
    print(
        f"HTS {vr_config.transport} {vr_config.host}:{vr_config.port}，等待追踪上限 {config.tracking_timeout_s:g} 秒。"
    )
    if vr_config.transport == "tcp_server":
        print(f"有线 TCP 用 ADB reverse 映射端口 {vr_config.port}，无线请填电脑 IP 和该端口。")
    print(f"戴好头显，在 Hand Tracking Streamer 启用{target}机器人 +X 方向，按 Start。", flush=True)
    try:
        from hand_tracking_sdk import TransportDisconnectedError, TransportError
    except ImportError as exc:
        print(f"ERROR: HTS SDK unavailable or incomplete. Install the SDK linked in README.md. {exc}", file=sys.stderr)
        return 2
    try:
        samples = capture_headings(vr_config, source=args.ref, config=config)
        if samples is None:
            print(f"等待有效的 {args.ref} 位姿超时，请检查 HTS 连接和追踪模式。", file=sys.stderr)
            return 1
    except TransportDisconnectedError as exc:
        print(f"ERROR: VR disconnected during calibration. {exc}", file=sys.stderr)
        return 1
    except (ImportError, OSError, TransportError) as exc:
        print(f"ERROR: HTS receiver failed. {exc}", file=sys.stderr)
        return 2

    try:
        forwards, received_ns = samples
        calibration = estimate_heading(forwards, config)
        output_path = save_vr_transform(
            calibration, args.output, source=args.ref, received_ns=received_ns, config=config
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"VR 朝向 {calibration.theta_deg:.2f}°，σ={calibration.std_deg:.2f}°，"
        f"采用 {calibration.frames}/{len(forwards)} 帧，"
        f"内点/全部接收跨度 {np.ptp(received_ns[calibration.inliers]) / 1e9:.3f}/{np.ptp(received_ns) / 1e9:.3f} s，"
        f"已保存到 {output_path}",
        flush=True,
    )
    play_wav("轴向已标定.wav")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nVR heading calibration interrupted.", file=sys.stderr)
        raise SystemExit(130) from None
