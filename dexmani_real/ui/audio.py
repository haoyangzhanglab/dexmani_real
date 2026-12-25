import subprocess
from dexmani_real.paths import ASSET_DIR
from dexmani_real.utils import logger

AUDIO_DIR = ASSET_DIR / "audio"

def play_wav(filename: str) -> None:
    try:
        subprocess.run(["aplay", "-q", AUDIO_DIR / filename], timeout=5, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Audio playback failed: %s", exc)
