"""离线查看 Raw episode 的观测与点云，或输出数据概要。"""

import argparse
import logging
import os
from pathlib import Path

from dexmani_real.config.real import load_config
from dexmani_real.data.reader import RawReader
from dexmani_real.utils.log import configure_logging
from dexmani_real.visualization.episode import show_episode

logger = logging.getLogger(__name__)


def print_episode_info(episode_path: Path, *, hoi: bool = True) -> None:
    import h5py

    with RawReader(episode_path) as reader:
        print(f"Episode: {episode_path} -> {reader.path}")
        print(f"RGB file exists: {reader.rgb_path.is_file()}")
        show_hoi = hoi and (reader.path / "hoi.h5").is_file()
        timing = reader.read_timing(source_clocks=("camera_ns",) if show_hoi else ())
        paired = timing["action_arm_publish_ns"] > 0
        for index, (start, stop) in enumerate(reader.segments):
            print(
                f"Segment {index}: rows [{start}, {stop}), arm+hand timestamps {paired[start:stop].sum()}/{stop - start}"
            )
        for name, value in reader.meta.items():
            print(f"  {name}: {value}")

        def describe(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  {name}: shape={obj.shape}, dtype={obj.dtype}")

        reader.data_file.visititems(describe)
        if show_hoi:
            annotations = reader.read_hoi(timing=timing)
            names = ", ".join(annotations.template["object_names"])
            print(f"HOI: {names}, complete scenes {annotations.valid.all(axis=1).sum()}/{len(timing)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("episode", type=Path, help="含 data.h5 与 rgb.mp4 的 Raw 目录")
    add("--max-frames", type=int, help="最多显示的帧数")
    add("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置")
    add("--info", action="store_true", help="只打印连续段与数据结构，不启动 Rerun")
    add("--point-cloud", action=argparse.BooleanOptionalAction, default=True, help="显示相机点云，关闭后仍显示手部点云")
    add("--no-hoi", action="store_true", help="跳过 HOI 标注")
    args = parser.parse_args(argv)
    episode_path = args.episode.expanduser()
    if not episode_path.is_dir():
        logger.error("Episode not found: %s", episode_path)
        return 1

    if args.info:
        print_episode_info(episode_path, hoi=not args.no_hoi)
        return 0

    runtime = load_config(args.config)
    os.environ.setdefault("RUST_LOG", "error")

    configure_logging()
    with RawReader(episode_path) as reader:
        show_episode(reader, runtime, point_cloud=args.point_cloud, max_frames=args.max_frames, hoi=not args.no_hoi)
    logger.info("数据已发送，脚本结束；可在 Rerun 中继续浏览。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
