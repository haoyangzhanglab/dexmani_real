"""从米制 CAD 或参考图准备任务跟踪网格。"""

import argparse
from pathlib import Path

from dexmani_real.object_tracking.reconstruction import prepare_task


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task-dir", type=Path, required=True, help="任务资产目录；相对 cwd，支持 ~")
    args = parser.parse_args(argv)
    prepare_task(args.task_dir)
    return 0


if __name__ == "__main__":
    main()
