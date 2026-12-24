"""按表面积分配配额，用 FPS 生成固定的任务级 1024 点模板。"""

from pathlib import Path

from dexmani_real.object_tracking.templates import sample_object_template
from dexmani_real.ui import cli


def main(argv: list[str] | None = None) -> int:
    parser = cli.experiment_parser(__doc__)
    parser.add_argument("--task-dir", type=Path, help="任务资产目录，相对 cwd，支持 ~")
    parser.add_argument("--overwrite", action="store_true", help="显式重建模板，可能改变点序")
    runtime, args = cli.parse_experiment(parser, argv)
    if args.task_dir is None and not args.print_config:
        parser.error("需要 --task-dir")
    try:
        if args.print_config:
            options = {"task_dir": args.task_dir, "overwrite": args.overwrite}
            cli.print_config(runtime, options, ("template_sampling.seed", "template_sampling.candidates_per_point"))
            return 0
        path = sample_object_template(args.task_dir, sampling=runtime.template_sampling, overwrite=args.overwrite)
    except (ImportError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
