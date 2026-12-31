import argparse
import os
import signal
from collections.abc import Callable
from pathlib import Path
import yaml
from pydantic_core import to_jsonable_python
from dexmani_real.configs.real import RealConfig, load_config
from dexmani_real.experiments import RECORD_MODES, prepare_experiment
from dexmani_real.utils import configure_logging
from dexmani_real.utils.processes import BackgroundShutdownTimeout, TerminationCheck, handle_sigterm

def nonnegative_index(value: str) -> int:
    index = int(value)
    if index < 0:
        raise argparse.ArgumentTypeError("索引必须从 0 开始")
    return index

class ConfigParser(argparse.ArgumentParser):
    def __init__(self, description: str):
        super().__init__(description=description, allow_abbrev=False)
        self.add_argument("--config", type=Path, action="append", help="覆盖默认配置的 YAML 文件，仅一次")
        self.mode = self.add_mutually_exclusive_group()
        self.mode.add_argument("--print-config", action="store_true", help="仅输出配置，不访问设备")

    def options(
        self,
        prepare: Callable[[RealConfig, dict], RealConfig] | None = None,
    ) -> tuple[RealConfig, dict]:
        options = vars(self.parse_args())
        print_config = options.pop("print_config")
        paths = options.pop("config") or []
        if len(paths) > 1:
            self.error("--config 只能指定一次")

        try:
            runtime = load_config(paths[0] if paths else None)
            if prepare:
                runtime = prepare(runtime, options)
        except (OSError, TypeError, ValueError) as exc:
            self.error(str(exc))

        if print_config:
            payload = to_jsonable_python({"session": options, **vars(runtime)})
            print(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), end="")
            self.exit()

        configure_logging()
        return runtime, options

def run_session_cli(run: Callable[[TerminationCheck], int | None]) -> int:
    with handle_sigterm() as termination_requested:
        try:
            exit_code = run(termination_requested)
        except BackgroundShutdownTimeout:
            # 设备已关闭，正常退出仍会等待卡住的后台线程。
            os._exit(1)

    if exit_code:
        return exit_code
    return 128 + signal.SIGTERM if termination_requested() else 0

def run_experiment(description: str, *, source: str) -> None:
    modes = RECORD_MODES[source]
    parser = ConfigParser(description)
    parser.set_defaults(source=source)
    parser.add_argument(
        "--record",
        choices=modes,
        default=modes[0],
        help="Raw 录制模式，state 不保存图像，默认 %(default)s",
    )
    parser.add_argument(
        "--no-tactile",
        action="store_true",
        help="跳过触觉清零与录制，仍保留 XHand 关节、电流和告警",
    )
    if source == "teleop":
        parser.add_argument("task_name", metavar="TASK", help="任务名，用作录制目录名")
    else:
        parser.add_argument("policy", type=Path, metavar="MODEL", help="可信的模型文件或训练目录")
        parser.mode.add_argument(
            "--check",
            action="store_true",
            help="加载检查点，用合成观测预热推理，不连接设备",
        )
    runtime, options = parser.options(prepare_experiment)

    # 所有脚本共用解析器，只有采集或部署需要加载完整会话。
    from dexmani_real.experiments.session import ExperimentSession

    check = options.pop("check", False)
    session = ExperimentSession(runtime, **options)
    if check:
        try:
            session.check()
        except (FileNotFoundError, NotImplementedError, ValueError) as exc:
            parser.error(str(exc))
        return
    raise SystemExit(run_session_cli(session.run))
