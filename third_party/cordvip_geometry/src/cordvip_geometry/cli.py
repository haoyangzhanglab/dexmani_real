"""物体分割、重建与尺度调整命令；解析不加载模型。"""

import argparse
import gc
from pathlib import Path
from .mesh import load_mesh, scale_mesh, scale_parameters
from .reconstruction import RECONSTRUCTION_MINIMUMS, load_shape_model, reconstruct_mesh, reconstruction_parameters
from .segmentation import SAM2Segmenter
from .visualization import choose, load_candidates, load_rgb_image, preview_mesh, save_candidates, save_selection
from .weights import DEFAULT_MODELS_DIR, DEFAULT_SAM_VARIANT, SAM_MODELS, download_models, resolve_sam_model

def probability(value):
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError("必须在 (0, 1) 内")
    return number


def models_directory(path):
    return Path(path).expanduser().resolve()


def add_segment_arguments(parser):
    parser.add_argument("--image", type=Path, required=True, help="按 EXIF 纠正朝向的物体照片")
    parser.add_argument("--prompt", required=True, help="英文物体描述")
    parser.add_argument("--instance", type=int, help="分割后按检测置信度降序排列的零起始候选索引")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--sam-variant", choices=SAM_MODELS, help=f"官方 SAM2.1 型号，默认 {DEFAULT_SAM_VARIANT}")
    parser.add_argument("--sam-checkpoint", type=Path, help="自训权重，须与 --sam-config 配对")
    parser.add_argument("--sam-config", help="自训模型在 SAM2 包内的配置")
    parser.add_argument("--box-threshold", type=probability, default=0.3)
    parser.add_argument("--text-threshold", type=probability, default=0.25)


def add_generate_arguments(parser):
    for key in RECONSTRUCTION_MINIMUMS:
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=argparse.SUPPRESS)
    parser.add_argument("--preview", action="store_true")


def add_scale_arguments(parser):
    parser.add_argument("--scale-to-meters", type=float)
    parser.add_argument("--size-axis", metavar="{x,y,z}")
    parser.add_argument("--size-meters", type=float)


def parse_args(argv=None):
    workspace = Path.cwd()
    parser = argparse.ArgumentParser(description="物体分割、重建和米制资产准备。")
    parser.set_defaults(workspace=workspace)
    commands = parser.add_subparsers(dest="command", required=True)

    segment = commands.add_parser("segment", help="分割并确认物体")
    add_segment_arguments(segment)
    segment.add_argument("--list-only", action="store_true", help="保存候选，稍后 select")

    select = commands.add_parser(
        "select",
        help="从已有候选确认物体",
        description=(
            "从 rgb.png 和 candidates.npz 选择物体，"
            "保存 mask.png、foreground_rgba.png 和 overlay.png。"
        ),
    )
    select.add_argument(
        "--segmentation-dir",
        type=Path,
        required=True,
        help="含 rgb.png 和 candidates.npz 的候选目录",
    )
    select.add_argument("--instance", type=int, help="已保存候选的零起始索引")
    select.add_argument("--headless", action="store_true")

    generate = commands.add_parser("generate", help="从 RGBA 生成未定尺度网格")
    generate.add_argument("--image", type=Path, required=True, help="透明背景 RGBA 文件")
    add_generate_arguments(generate)

    reconstruct = commands.add_parser("reconstruct", help="分割与重建，给定尺度时保存米制网格")
    add_segment_arguments(reconstruct)
    add_generate_arguments(reconstruct)
    add_scale_arguments(reconstruct)

    scale = commands.add_parser("scale", help="将已有网格缩放为米制网格")
    scale.add_argument("--mesh", type=Path, required=True)
    scale.add_argument("--preview", action="store_true")
    add_scale_arguments(scale)

    preview = commands.add_parser("preview", help="预览网格")
    preview.add_argument("--mesh", type=Path, required=True)
    preview.add_argument("--units", choices=("unscaled", "m"), default="unscaled")
    for command in (segment, select, generate, reconstruct, scale):
        command.add_argument("--output", type=Path, required=True, help="输出目录")

    download = commands.add_parser("download", help="下载固定版本的模型权重")
    for command in (segment, generate, reconstruct, download):
        command.add_argument("--models-dir", type=models_directory, default=workspace / DEFAULT_MODELS_DIR)
    download.add_argument(
        "--models",
        nargs="+",
        choices=("grounding", "sam", "shape", "cutie"),
        default=["grounding", "sam", "cutie"],
    )
    download.add_argument("--sam-variant", choices=SAM_MODELS, default=DEFAULT_SAM_VARIANT)

    args = parser.parse_args(argv)
    if args.command == "reconstruct" and args.headless and args.preview:
        parser.error("--headless 与 --preview 不能同时使用")
    try:
        if args.command in {"generate", "reconstruct"}:
            args.parameters = reconstruction_parameters(vars(args))
        if args.command in {"scale", "reconstruct"}:
            args.scaling = scale_parameters(vars(args), required=args.command == "scale")
        if args.command in {"segment", "reconstruct"}:
            args.sam_checkpoint, args.sam_config = resolve_sam_model(
                args.models_dir, args.sam_variant, args.sam_checkpoint, args.sam_config
            )
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv=None):
    args = parse_args(argv)
    command = args.command
    if command == "download":
        download_models(args.models, args.models_dir, args.sam_variant)
        return 0

    if command == "preview":
        preview_mesh(args.mesh, units=args.units)
        return 0

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    if command == "select":
        rgb, candidates = load_candidates(args.segmentation_dir)
    elif command in {"segment", "reconstruct"}:
        rgb = load_rgb_image(args.image)
        segmenter = SAM2Segmenter(args.workspace, args.sam_checkpoint, args.sam_config, args.models_dir)
        candidates = segmenter.predict(rgb, args.prompt, args.box_threshold, args.text_threshold)
        if not candidates:
            raise ValueError("没有检测到目标，请调整 prompt")
        if command == "segment" and args.list_only:
            save_candidates(output, rgb, candidates)
            return 0

    if command in {"segment", "select", "reconstruct"}:
        index = choose(rgb, candidates, args.instance, headless=args.headless)
        rgba = save_selection(output, rgb, candidates, index)
        if command != "reconstruct":
            return 0
        del segmenter
        import torch

        gc.collect()
        torch.cuda.empty_cache()

    if command == "scale":
        mesh = load_mesh(args.mesh)
    else:
        from PIL import Image

        model = load_shape_model(args.workspace, args.models_dir)
        with (Image.open(args.image) if command == "generate" else rgba) as image:
            mesh = reconstruct_mesh(model, image, **args.parameters)
        mesh.export(output / "mesh_unscaled.obj")

    if command in {"scale", "reconstruct"} and args.scaling:
        path = output / "mesh_m.obj"
        scale_mesh(mesh, **args.scaling).export(path)
        if args.preview:
            preview_mesh(path, units="m")
    elif args.preview:
        preview_mesh(output / "mesh_unscaled.obj")
    return 0
