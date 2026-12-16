"""从安装位置定位仓库资产与标定文件，不依赖启动目录。"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
ASSET_DIR = PROJECT_DIR / "assets"
CALIBRATION_DIR = PACKAGE_DIR / "configs" / "calibration"

CAMERAS_PATH = CALIBRATION_DIR / "cameras.json"
TABLE_PLANE_PATH = CALIBRATION_DIR / "table_plane.json"
VR_TRANSFORM_PATH = CALIBRATION_DIR / "vr_transform.json"

TABLE_PLANE_RELATIVE_PATH = TABLE_PLANE_PATH.relative_to(PROJECT_DIR).as_posix()
