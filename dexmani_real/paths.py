from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
ASSET_DIR, PRESET_DIR = PROJECT_DIR / "assets", PACKAGE_DIR / "configs" / "presets"
