"""离线跟踪已发布 Raw，短暂缺帧时保持最近一次完整场景。"""

import argparse
from pathlib import Path

from dexmani_real.configs.real import load_config
from dexmani_real.dataprocess.annotation import annotate_episodes
from dexmani_real.storage.episode_manager import discover_episode_dirs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input_root", metavar="INPUT_ROOT", type=Path, help="单条示教或包含 episode_* 的目录，支持 ~")
    parser.add_argument("--task-dir", type=Path, required=True, help="任务资产目录；相对 cwd，支持 ~")
    parser.add_argument("--config", type=Path, help="导出 CONFIG: RealConfig 的可信 Python 配置")
    parser.add_argument("--overwrite", action="store_true", help="显式重算并原子替换已有 hoi.h5")
    parser.add_argument("--repair-gaps", action="store_true", help="离线回补有同段观测锚点的短位姿缺口")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    annotate_episodes(
        discover_episode_dirs(args.input_root),
        args.task_dir,
        overwrite=args.overwrite,
        repair_gaps=args.repair_gaps,
        tracking_config=config.hoi_tracking,
        hoi_max_age_s=config.execution.hoi_max_age_s,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
