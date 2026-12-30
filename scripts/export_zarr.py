from pathlib import Path
from dexmani_real.datasets.training.export import DEFAULT_SUPERVISION, FEATURE_FIELDS, export_zarr
from dexmani_real.datasets.training.quality import SUPERVISION_SOURCES
from dexmani_real.observations.spec import TACTILE_CHANNEL_BY_FIELD
from dexmani_real.ui.cli import ConfigParser

FIELD_PRESETS = {
    "rgb": ("joint_state", "rgb", "action"),
    "cloud": ("joint_state", "point_cloud", "action"),
    "hoi": ("joint_state", "hand_pointcloud", "object_pointcloud", "action"),
    "tactile": ("joint_state", "finger_tactile_force", "taxel_xyz", "taxel_tactile_force", "action"),
}

class ExportParser(ConfigParser):
    def parse_args(self, args=None, namespace=None):
        opts = super().parse_args(args, namespace)
        if opts.with_tactile and (opts.fields or opts.preset == "tactile"):
            self.error("--with-tactile 仅用于 rgb、cloud 或 hoi 预设")
        opts.fields = opts.fields or FIELD_PRESETS[opts.preset]
        if opts.with_tactile:
            opts.fields += tuple(TACTILE_CHANNEL_BY_FIELD)
        del opts.preset, opts.with_tactile
        return opts

if __name__ == "__main__":
    parser = ExportParser("按完整 Episode 从 Raw 导出训练 Zarr")
    add = parser.add_argument
    add("input_root", type=Path, nargs="?")
    add(
        "--session", dest="sessions", action="append",
        nargs=2, default=[], metavar=("NAME", "DIR"),
    )
    add(
        "--output", dest="output_path", required=True, type=Path,
        help="新的 Zarr 目录，验收报告在完整目录名后追加 .export_report.json",
    )
    add("--holdout", type=Path, help="按已有 Zarr 的 episode_id 排除留出集")
    add(
        "--supervision", choices=SUPERVISION_SOURCES, default=DEFAULT_SUPERVISION,
        help="human 选示教和 DAgger 专家段，policy 仅选自主执行录制。默认 %(default)s，纯观测也适用",
    )

    field = parser.add_mutually_exclusive_group().add_argument
    field(
        "--preset", choices=FIELD_PRESETS, default="cloud",
        help="默认 %(default)s。tactile 导出合力、触点坐标和分布力，无需图像",
    )
    field(
        "--fields", choices=FEATURE_FIELDS, nargs="+", metavar="FIELD",
        help=", ".join(FEATURE_FIELDS),
    )
    add("--with-tactile", action="store_true", help="为 rgb、cloud 或 hoi 追加合力和分布力")
    add("--include", action="append", metavar="ID", help="仅导出指定来源，可重复")

    cfg, opts = parser.options()
    export_zarr(runtime=cfg, **opts)
