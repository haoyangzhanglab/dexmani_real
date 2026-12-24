"""离线跟踪已发布 Raw，短暂缺帧时保持最近一次完整场景。"""

from pathlib import Path

from dexmani_real.datasets.annotate_hoi import annotate_episodes
from dexmani_real.datasets.raw.files import discover_episode_dirs
from dexmani_real.ui import cli


def main(argv=None):
    parser = cli.experiment_parser(__doc__)
    parser.add_argument(
        "input_root", metavar="INPUT_ROOT", nargs="?", type=Path, help="单条示教或包含 episode_* 的目录，支持 ~"
    )
    parser.add_argument("--task-dir", type=Path, help="任务资产目录，相对 cwd，支持 ~")
    parser.add_argument("--overwrite", action="store_true", help="显式重算并原子替换已有 hoi.h5")
    parser.add_argument("--repair-gaps", action="store_true", help="离线回补有同段观测锚点的短位姿缺口")
    runtime, args = cli.parse_experiment(parser, argv)
    if not args.print_config and (args.input_root is None or args.task_dir is None):
        parser.error("需要 INPUT_ROOT 和 --task-dir")
    if args.print_config:
        options = {k: v for k, v in vars(args).items() if k != "config"}
        sections = ("execution.hoi_max_age_s", "hoi_tracking")
        cli.print_config(runtime, options, sections + (("hoi_repair_window_s",) if args.repair_gaps else ()))
        return 0
    annotate_episodes(
        discover_episode_dirs(args.input_root),
        args.task_dir,
        runtime,
        overwrite=args.overwrite,
        repair_gaps=args.repair_gaps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
