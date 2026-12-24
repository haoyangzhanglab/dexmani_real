"""RealSense 与 VR 采集参数。"""

from dataclasses import dataclass

from dexmani_real.configs.validation import require_integers, require_positive


@dataclass(frozen=True)
class CameraConfig:
    serial: str | None
    width: int
    height: int
    fps: int
    # 消费者从首次主机接收时刻计龄；点云处理也消耗这份预算。
    max_frame_age_s: float
    l515_visual_preset: int
    l515_confidence_threshold: int | None
    warmup_frames: int

    @property
    def image_shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    def validate(self) -> None:
        require_positive(self, "max_frame_age_s")
        require_integers(self, "width", "height", "fps", minimum=1)
        require_integers(self, "warmup_frames", minimum=0)
        if self.serial is not None and (not isinstance(self.serial, str) or not self.serial.strip()):
            raise ValueError("camera serial must be a non-empty string or None")


@dataclass(frozen=True)
class VRConfig:
    transport: str
    host: str
    port: int

    def validate(self) -> None:
        if self.transport not in ("udp", "tcp_server", "tcp_client"):
            raise ValueError("VR transport must be udp, tcp_server, or tcp_client")
        if not isinstance(self.host, str) or not self.host or any(c.isspace() or c == "\0" for c in self.host):
            raise ValueError("VR host must be a non-empty address without whitespace or NUL")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("VR port must be an integer in [1, 65535]")
