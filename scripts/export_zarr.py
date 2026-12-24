from pathlib import Path

from dexmani_real.datasets.training import zarr_dataset as fields
from dexmani_real.datasets.training.export import export_zarr
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import require

FIELD_PRESETS = {
    "dp": ("joint_state", "rgb", "action"),
    "dp3": ("joint_state", "point_cloud", "action"),
    "flowmatch": ("joint_state", "point_cloud", "action", "rgb", "camera_intrinsic", "camera_extrinsic"),
    "cordvip": ("joint_state", "hand_pointcloud", "object_pointcloud", "action"),
}


def preset_fields(name):
    require(name in FIELD_PRESETS, f"unknown preset: {name}")
    return FIELD_PRESETS[name]


if __name__ == "__main__":
    parser = ConfigParser("将 Raw v2 导出为 Real Zarr v2")
    add = parser.add_argument
    add("input_root", type=Path, nargs="?")
    add("--session", dest="sessions", action="append", nargs=2, default=[], metavar=("NAME", "DIR"))
    add("--output", dest="output_path", required=True, type=Path, help="新的 Zarr 目录")
    add("--holdout", type=Path, help="按已有 Zarr 的 episode_id 排除留出集")
    add("--supervision", choices=fields.SUPERVISION_SOURCES, default="human")
    add("--reviewed-prefix", action="append", nargs=2, default=[], metavar=("ID", "STOP"))
    add("--repaired-hoi", action="store_true")
    field = parser.add_mutually_exclusive_group().add_argument
    field(
        "--preset",
        dest="fields",
        type=preset_fields,
        default="dp3",
        metavar="{" + ",".join(FIELD_PRESETS) + "}",
        help="默认 dp3",
    )
    field("--fields", choices=fields.FEATURE_FIELDS, nargs="+", metavar="FIELD", help=", ".join(fields.FEATURE_FIELDS))
    add("--include", action="append", metavar="ID", help="仅导出指定来源，可重复")
    with parser.options() as (cfg, opts):
        prefixes = opts.pop("reviewed_prefix")
        reviewed = {source: int(stop) for source, stop in prefixes}
        require(len(reviewed) == len(prefixes), "每个来源只能指定一个审核前缀")
        export_zarr(runtime=cfg, reviewed_prefixes=reviewed, **opts)
