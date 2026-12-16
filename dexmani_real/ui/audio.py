"""Linux WAV 提示。控制线程只更新下一条待播提示。"""

import logging
import subprocess
import threading

from dexmani_real.paths import ASSET_DIR

logger = logging.getLogger(__name__)
AUDIO_DIR = ASSET_DIR / "audio"

EVENT_FILES = {
    "begin": "遥操作启动.wav",
    "quit": "准备退出遥操作.wav",
    "save": "成功保存轨迹.wav",
    "discard": "放弃保存轨迹.wav",
    "home": "即将回到初始姿态.wav",
    "home_done": "已经回到初始姿态.wav",
    "emergency": "意外的事情出现了.wav",
}


def play_wav(filename: str) -> None:
    """标定或会话结束时同步播报。"""
    try:
        subprocess.run(["aplay", "-q", AUDIO_DIR / filename], timeout=5, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Audio playback failed: %s", exc)


class AudioFeedback(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True, name="audio-feedback")
        self.condition = threading.Condition()
        self.pending = ""
        self.closed = False
        self.emergency_announced = False
        self.playing: subprocess.Popen | None = None

    def play(self, event: str) -> None:
        with self.condition:
            if self.closed or (event == "emergency" and self.emergency_announced):
                return
            if event == "emergency":
                self.emergency_announced = True
            self.pending = EVENT_FILES[event]
            self.condition.notify()

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify()
            if self.playing is not None:
                self.playing.kill()
        if self.ident is not None:
            self.join(timeout=1)
        if self.is_alive():
            raise TimeoutError("Audio worker still active after 1s")

    def run(self) -> None:
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending or self.closed)
                if self.closed:
                    return
                path, self.pending = AUDIO_DIR / self.pending, ""
            try:
                if not path.is_file():
                    logger.warning("Audio file not found: %s", path)
                    continue
                # 启动和等待播放器均在锁外，避免阻塞按键和控制循环。
                with subprocess.Popen(["aplay", "-q", path]) as player:
                    with self.condition:
                        if self.closed:
                            player.kill()
                            return
                        self.playing = player
                    status = player.wait()
                    with self.condition:
                        self.playing = None
                    if status and not self.closed:
                        raise subprocess.CalledProcessError(status, player.args)
            except (OSError, subprocess.CalledProcessError) as exc:
                logger.warning("Audio disabled: %s", exc)
                with self.condition:
                    self.closed = True
                return
