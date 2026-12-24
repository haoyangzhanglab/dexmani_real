"""从 XHand 网格生成局部 XYZ 模板，导出和部署通过 FK 复用固定的点序。"""

from dataclasses import replace
from pathlib import Path

from dexmani_real.observations.hand_template import generate_hand_template, hand_template_path
from dexmani_real.ui import cli


def main(argv: list[str] | None = None) -> int:
    parser = cli.experiment_parser(__doc__)
    parser.add_argument("--num-points", type=int, help="覆盖 hand_num_points")
    parser.add_argument("--output-dir", type=Path, help="覆盖 environment.hand_template_dir")
    parser.add_argument("--overwrite", action="store_true", help="显式替换已有模板，可能改变点序")
    runtime, args = cli.parse_experiment(parser, argv)
    try:
        if args.num_points is not None:
            runtime = replace(runtime, hand_num_points=args.num_points)
        if args.output_dir is not None:
            environment = replace(runtime.environment, hand_template_dir=str(args.output_dir))
            runtime = replace(runtime, environment=environment)
        directory = runtime.environment.hand_template_dir
        if args.print_config:
            path = hand_template_path(runtime.hand_num_points, directory)
            options = {"output": path, "overwrite": args.overwrite}
            cli.print_config(
                runtime, options, ("hand_num_points", "environment.hand_template_dir", "template_sampling")
            )
            return 0
        path = generate_hand_template(
            runtime.hand_num_points, sampling=runtime.template_sampling, output_dir=directory, overwrite=args.overwrite
        )
    except (ImportError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {path}: {runtime.hand_num_points} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
