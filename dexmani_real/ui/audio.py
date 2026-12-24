import subprocess
from concurrent.futures import ThreadPoolExecutor

from dexmani_real.paths import ASSET_DIR
from dexmani_real.utils import logger

AUDIO_DIR = ASSET_DIR / "audio"


def play_wav(filename: str) -> None:
    try:
        subprocess.run(["aplay", "-q", AUDIO_DIR / filename], timeout=5, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Audio playback failed: %s", exc)


class AudioFeedback:
    def __init__(self):
        self.player = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audio")

    def play(self, filename):
        self.player.submit(play_wav, filename)

    def close(self):
        self.player.shutdown(cancel_futures=True)
