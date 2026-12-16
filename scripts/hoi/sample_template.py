"""按表面积分配配额，用 FPS 生成固定的任务级 1024 点模板。"""

import argparse
from pathlib import Path

from dexmani_real.dataprocess.templates import sample_template


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task-dir", type=Path, required=True, help="任务资产目录；相对 cwd，支持 ~")
    parser.add_argument("--overwrite", action="store_true", help="显式重建模板，可能改变点序")
    args = parser.parse_args(argv)
    print(sample_template(args.task_dir, overwrite=args.overwrite))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
