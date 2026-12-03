"""RealSense 与 VR 采集参数。"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class CameraConfig:
    serial: str | None = None
    width: int = 640
    height: int = 480
    fps: int = 30
    # 消费者从首次主机接收时刻计龄；点云处理也消耗这份预算。
    max_frame_age_s: float = 4 / 30
    l515_visual_preset: int = 5
    l515_confidence_threshold: int | None = None

    @property
    def image_shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    def validate(self) -> None:
        if not isfinite(self.max_frame_age_s) or self.max_frame_age_s <= 0:
            raise ValueError("camera max_frame_age_s must be finite and positive")
        for name in ("width", "height", "fps"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"camera {name} must be a positive integer")
        if self.serial is not None and (
            not isinstance(self.serial, str) or not self.serial.strip()
        ):
            raise ValueError("camera serial must be a non-empty string or None")


@dataclass(frozen=True)
class VRConfig:
    transport: str = "tcp_server"
    host: str = "0.0.0.0"
    port: int = 8000

    def validate(self) -> None:
        if not isinstance(self.transport, str) or self.transport not in (
            "udp",
            "tcp_server",
            "tcp_client",
        ):
            raise ValueError("VR transport must be udp, tcp_server, or tcp_client")
        if (
            not isinstance(self.host, str)
            or not self.host
            or any(char.isspace() or char == "\0" for char in self.host)
        ):
            raise ValueError(
                "VR host must be a non-empty address without whitespace or NUL"
            )
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("VR port must be an integer in [1, 65535]")
