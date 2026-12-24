"""离线查看 Raw episode 的观测与点云，或输出数据概要。"""

import argparse
import logging
import os
from pathlib import Path

from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.ui import cli
from dexmani_real.utils.log import configure_logging

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add = parser.add_argument
    add("episode", type=Path, help="含 data.h5 和 episode.json 的 Raw 目录，未录制 RGB-D 时使用 --info")
    add("--max-frames", type=int, help="最多显示的控制拍数，短预览只解码到所需的最后一张配图")
    add("--config", type=Path, help="YAML 实验配置")
    add("--info", action="store_true", help="只打印来源、连续段、提交与标注覆盖，不启动 Rerun")
    add("--aligned", action="store_true", help="按控制拍查看插值关节和配对相机帧")
    add("--point-cloud", action=argparse.BooleanOptionalAction, default=True, help="显示相机点云，关闭后仍显示手部点云")
    add("--no-hoi", action="store_true", help="跳过 HOI 标注")
    runtime, args = cli.parse_experiment(parser, argv)
    configure_logging()
    from dexmani_real.datasets.raw.reader import RawEpisodeReader

    with RawEpisodeReader(args.episode, tactile=() if args.info else ("aggregate",)) as reader:
        if args.info:
            from dexmani_real.datasets.inspect_episode import print_episode_info

            print_episode_info(reader, hoi=not args.no_hoi)
            return 0
        os.environ.setdefault("RUST_LOG", "error")
        from dexmani_real.ui.episode import show_episode

        show_episode(
            reader,
            runtime,
            point_cloud=args.point_cloud,
            max_frames=args.max_frames,
            hoi=not args.no_hoi,
            aligned=args.aligned,
        )
    logger.info("数据已发送，脚本结束；可在 Rerun 中继续浏览。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RawDataError as exc:
        raise SystemExit(str(exc)) from None
