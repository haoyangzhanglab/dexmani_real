"""离线生成手部 link 局部 XYZ 模板，运行时仅按 FK 变换组装。"""

import argparse
from pathlib import Path

from dexmani_real.configs.perception import DEFAULT_HAND_NUM_POINTS
from dexmani_real.dataprocess.templates import generate_hand_template
from dexmani_real.perception.features import HAND_TEMPLATE_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-points", type=int, default=DEFAULT_HAND_NUM_POINTS)
    parser.add_argument("--output-dir", type=Path, default=HAND_TEMPLATE_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    path = generate_hand_template(args.num_points, output_dir=args.output_dir, overwrite=args.overwrite)
    print(f"Saved {path}: {args.num_points} points")


if __name__ == "__main__":
    main()
