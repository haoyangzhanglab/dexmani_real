"""从安装位置定位仓库资产与标定文件，不依赖启动目录。"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
ASSET_DIR = PROJECT_DIR / "assets"
CONFIG_DIR = PACKAGE_DIR / "configs"
PRESET_DIR = CONFIG_DIR / "presets"
CALIBRATION_DIR = CONFIG_DIR / "calibration"

CAMERAS_PATH = CALIBRATION_DIR / "cameras.json"
VR_TRANSFORM_PATH = CALIBRATION_DIR / "vr_transform.json"
