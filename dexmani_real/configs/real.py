"""从随包默认值和单份实验文件构造不可变的真机配置。"""

import math
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args, get_origin

from dexmani_real.configs.control.ik import IKConfig, MotionConfig, WorkspaceBounds
from dexmani_real.configs.control.retargeting import DEFAULT_RETARGETING, HandRetargetingConfig
from dexmani_real.configs.control.teleop import DEFAULT_TELEOP, JogConfig, TeleopConfig
from dexmani_real.configs.deploy import DEFAULT_EXECUTION, DEFAULT_REPLAY, ExecutionConfig, ReplayConfig, RunConfig
from dexmani_real.configs.devices.sensors import CameraConfig, VRConfig
from dexmani_real.configs.devices.xarm7 import HomingConfig, XArm7Config
from dexmani_real.configs.devices.xhand import MAX_COMMAND_HZ, HandCheckConfig, XHandConfig
from dexmani_real.configs.io import DEFAULTS, DEVICES, read_yaml
from dexmani_real.configs.perception.calibration import DEFAULT_CALIBRATION, CalibrationConfig
from dexmani_real.configs.perception.pointcloud import (
    DEFAULT_POINTCLOUD,
    DEFAULT_TEMPLATE_SAMPLING,
    PointCloudConfig,
    TemplateSamplingConfig,
)

if TYPE_CHECKING:
    from cordvip_geometry import TrackingConfig


@dataclass(frozen=True)
class EnvironmentConfig:
    workspace: WorkspaceBounds
    # 末端策略请求和已有越界起点的最大容差。IK 不允许从名义工作区向外越界。
    eef_workspace_tolerance_m: float
    # 供桌面标定和场景点云去桌面使用。
    table_plane_path: str | None
    hand_template_dir: str | None


_ARM = DEVICES["arm"]
_ENVIRONMENT = DEFAULTS["environment"]
# 这几组从 YAML 构造的配置均不可变。覆盖实验参数时只替换变化的分组。
_DEFAULT_ARM = XArm7Config(**(_ARM | {"homing": HomingConfig(**_ARM["homing"])}))
_DEFAULT_HAND = XHandConfig(**DEVICES["hand"])
_DEFAULT_VR = VRConfig(**DEVICES["vr"])
_DEFAULT_CAMERA = CameraConfig(**DEVICES["camera"])
_DEFAULT_ENVIRONMENT = EnvironmentConfig(**(_ENVIRONMENT | {"workspace": WorkspaceBounds(**_ENVIRONMENT["workspace"])}))
_DEFAULT_MOTION = MotionConfig(**DEFAULTS["motion"])
_DEFAULT_JOG = JogConfig(**DEFAULTS["jog"])
_DEFAULT_IK = IKConfig(**DEFAULTS["ik"])
_DEFAULT_RUN = RunConfig(**DEFAULTS["run"])
_DEFAULT_HAND_CHECK = HandCheckConfig(**DEFAULTS["hand_check"])


@dataclass(frozen=True)
class RealConfig:
    """一套有效实验参数。设备规格和算法参数各自由对应模块定义。"""

    execution: ExecutionConfig = DEFAULT_EXECUTION
    arm: XArm7Config = _DEFAULT_ARM
    hand: XHandConfig = _DEFAULT_HAND
    motion: MotionConfig = _DEFAULT_MOTION
    teleop: TeleopConfig = DEFAULT_TELEOP
    jog: JogConfig = _DEFAULT_JOG
    vr: VRConfig = _DEFAULT_VR
    camera: CameraConfig = _DEFAULT_CAMERA
    pointcloud: PointCloudConfig = DEFAULT_POINTCLOUD
    hand_num_points: int = DEFAULTS["hand_num_points"]
    hand_retargeting: HandRetargetingConfig = DEFAULT_RETARGETING
    environment: EnvironmentConfig = _DEFAULT_ENVIRONMENT
    # 只在使用物体跟踪时加载可选后端。None 使用该后端的默认设置。
    hoi_tracking: "TrackingConfig | None" = None
    hoi_repair_window_s: float = DEFAULTS["hoi_repair_window_s"]
    ik: IKConfig = _DEFAULT_IK
    run: RunConfig = _DEFAULT_RUN
    replay: ReplayConfig = DEFAULT_REPLAY
    calibration: CalibrationConfig = DEFAULT_CALIBRATION
    template_sampling: TemplateSamplingConfig = DEFAULT_TEMPLATE_SAMPLING
    hand_check: HandCheckConfig = _DEFAULT_HAND_CHECK

    def load_pointcloud_plane(self) -> tuple[float, float, float, float] | None:
        if not self.pointcloud.remove_table:
            return None
        from dexmani_real.geometry.calibration import load_table_plane

        return load_table_plane(self.environment.table_plane_path)

    def validate_robot(self, *, hand_target_hz: float | None = None) -> None:
        """连接前检查设备配置。仅连续下发手部目标的模式传入频率。"""
        self.arm.validate()
        self.hand.validate()
        if self.hand.enabled and hand_target_hz is not None and hand_target_hz > MAX_COMMAND_HZ:
            raise ValueError(f"XHand targets exceed the documented {MAX_COMMAND_HZ} Hz upper bound")


def _setting_value(name: str, value, current, annotation):
    """YAML 的 bool、数字、空值有不同的控制语义，不能隐式互转。"""
    choices = get_args(annotation)
    if value is None and type(None) in choices:
        return None
    if get_origin(annotation) is Literal and value not in choices:
        raise ValueError(f"{name} must be one of {choices}")
    if isinstance(current, tuple):
        if not isinstance(value, list) or len(value) != len(current):
            raise TypeError(f"{name} requires {len(current)} values")
        if all(type(v) is int for v in current):
            if not all(type(v) is int for v in value):
                raise TypeError(f"{name} requires integers")
            return tuple(value)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in value):
            raise TypeError(f"{name} requires finite numbers")
        return tuple(map(float, value))

    expected = type(current) if current is not None else next(t for t in choices if t is not type(None))
    if expected is float and type(value) is int:
        value = float(value)
    if type(value) is not expected:
        raise TypeError(f"{name} must be {expected.__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _apply_overrides(config, updates: dict, prefix: str = ""):
    """只覆盖显式声明的字段，避免拼错参数后带着默认值开始实验。"""
    options = {item.name: item.type for item in fields(config) if item.init}
    changes = {}
    for key, value in updates.items():
        name = prefix + key
        if key not in options:
            raise ValueError(f"unknown experiment setting: {name}")
        # YAML 留空也会解析为 null。取消策略限时需要显式传入 --max-duration none。
        if name in ("run.num_episodes", "run.max_duration_s") and value is None:
            raise ValueError(f"{name} must be a positive number in YAML")
        current = getattr(config, key)
        if name == "hoi_tracking":
            if value is None:
                continue
            from cordvip_geometry import TrackingConfig

            current = TrackingConfig()
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"{name} must be a mapping")
            changes[key] = _apply_overrides(current, value, name + ".")
        else:
            changes[key] = _setting_value(name, value, current, options[key])
    return replace(config, **changes)


def load_config(path: str | Path | None = None) -> RealConfig:
    """在随包默认值上应用一份 YAML 实验配置。"""
    if path is None:
        return RealConfig()
    path = Path(path).expanduser()
    if path.suffix not in (".yaml", ".yml"):
        raise ValueError(f"{path}: expected a YAML experiment (.yaml or .yml)")
    return _apply_overrides(RealConfig(), read_yaml(path))


def load_session_config(options: dict) -> RealConfig:
    """从命令行取出实验覆盖项，余下参数直接交给采集或策略会话。"""
    runtime = load_config(options.pop("config"))
    # argparse.SUPPRESS 使显式的 seed=0 和不限时与未传参数可区分。
    run = {key: options.pop(key) for key in vars(runtime.run) if key in options}
    if run:
        runtime = replace(runtime, run=replace(runtime.run, **run))
    if "action_steps" in options:
        runtime = replace(runtime, execution=replace(runtime.execution, action_steps=options.pop("action_steps")))
    return runtime
