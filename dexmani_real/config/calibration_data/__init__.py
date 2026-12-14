"""当前标定数据的默认位置；导入时不读取标定文件。"""

from pathlib import Path

from dexmani_real import PROJECT_DIR

CALIBRATION_DIR = Path(__file__).resolve().parent

CAMERAS_PATH = CALIBRATION_DIR / "cameras.json"
TABLE_PLANE_PATH = CALIBRATION_DIR / "table_plane.json"
VR_TRANSFORM_PATH = CALIBRATION_DIR / "vr_transform.json"

TABLE_PLANE_RELATIVE_PATH = TABLE_PLANE_PATH.relative_to(PROJECT_DIR).as_posix()
