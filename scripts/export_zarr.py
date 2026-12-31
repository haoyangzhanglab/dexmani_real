from pathlib import Path
from dexmani_real.configs.real import EXPORT_PRESETS
from dexmani_real.datasets.training.export import export_zarr
from dexmani_real.datasets.training.quality import SUPERVISION_SOURCES
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import require

def prepare_export(runtime, options):
    require(options["input_root"] or runtime.export.sessions, "请指定 INPUT 或 export.sessions")
    options["fields"] = runtime.export.fields(options.pop("preset"))
    return runtime

def main() -> None:
    parser = ConfigParser("按完整 Episode 从 Raw 导出训练 Zarr")
    parser.add_argument("input_root", type=Path, nargs="?", metavar="INPUT")
    parser.add_argument("--output", dest="output_path", type=Path, required=True, help="新的 Zarr 目录")
    parser.add_argument(
        "--preset",
        default="cloud",
        metavar="NAME",
        help=f"{', '.join(EXPORT_PRESETS)} 或 export.presets 中的名称，默认 %(default)s",
    )
    parser.add_argument(
        "--supervision",
        choices=SUPERVISION_SOURCES,
        default="human",
        help="human 选示教和 DAgger 专家段，policy 仅选自主执行录制，默认 %(default)s",
    )
    runtime, options = parser.options(prepare_export)

    try:
        export_zarr(runtime=runtime, **options)
    except (FileExistsError, FileNotFoundError, NotADirectoryError, ValueError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")

if __name__ == "__main__":
    main()
