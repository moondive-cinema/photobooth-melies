"""
booth_config.py — 포토부스 물리 설정 및 카메라 캘리브레이션

역할:
  - 픽셀 y좌표 → 실제 높이(m) 변환 LUT 제공
  - 부스 설치 시 1회 계산, 배경 프리셋과 독립

카메라 모델: 핀홀 (pinhole)
  - 카메라 높이, 피사체 거리, 틸트각, 센서/렌즈 파라미터로 높이 역산
  - Canon R100 + RF 35mm f/1.4 (APS-C 1.6x → 환산 56mm) 기본값

사용:
    config = BoothConfig()
    lut = config.build_height_lut(image_height=1080)  # shape: (1080,)
    # lut[y] = 해당 픽셀 행의 실제 높이 (m)
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class BoothConfig:
    # ── 카메라 위치 ──────────────────────────────────────────────────────────
    camera_height_m: float = 1.40     # 렌즈 중심 높이
    subject_distance_m: float = 2.00  # 카메라 ↔ 피사체 수평 거리
    camera_tilt_deg: float = -3.0     # 틸트각 (음수=하향, 양수=상향)

    # ── 렌즈/센서 (Canon R100 + RF 35mm f/1.4, APS-C) ───────────────────────
    focal_length_mm: float = 35.0
    sensor_height_mm: float = 15.6   # APS-C 세로
    crop_factor: float = 1.6

    # ── 높이 정규화 기준 ──────────────────────────────────────────────────────
    # ambient weight 계산 시 [0,1]로 normalize할 높이 범위
    height_norm_top_m: float = 1.80   # 이 높이 이상 → w_sky = 1
    height_norm_bot_m: float = 0.50   # 이 높이 이하 → w_ground = 1

    def build_height_lut(self, image_height: int) -> np.ndarray:
        """픽셀 행 y → 실제 높이(m) 변환 LUT.

        핀홀 모델:
            pixel_y → 센서 y offset → 광선 각도 → 피사체 평면 교점 높이

        Returns:
            np.ndarray shape (image_height,), dtype float32
        """
        H = image_height
        # 센서 중심 기준 y offset (위=양수, 아래=음수)
        y_pixels = np.arange(H, dtype=np.float64)
        y_sensor = (0.5 - y_pixels / H) * self.sensor_height_mm   # mm

        # 광선 각도 (카메라 좌표계, 수평=0)
        angle_from_optical = np.arctan(y_sensor / self.focal_length_mm)   # rad
        tilt_rad = np.radians(self.camera_tilt_deg)

        # 광선의 실제 앙각 (아래=음수)
        ray_angle = tilt_rad + angle_from_optical

        # 피사체 거리 d에서의 높이
        real_height = self.camera_height_m + self.subject_distance_m * np.tan(ray_angle)

        return real_height.astype(np.float32)

    def height_to_weights(
        self, height_lut: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """높이 → (w_sky, w_ground) smoothstep 가중치.

        Returns:
            w_sky    : shape (H,), 상부일수록 1에 가까움
            w_ground : shape (H,), 하부일수록 1에 가까움
        """
        h_top = self.height_norm_top_m
        h_bot = self.height_norm_bot_m
        h_mid = (h_top + h_bot) / 2.0

        def smoothstep(edge0, edge1, x):
            t = np.clip((x - edge0) / (edge1 - edge0 + 1e-9), 0.0, 1.0)
            return (t * t * (3.0 - 2.0 * t)).astype(np.float32)

        # sky: 상부(h_top)에서 1, 중간(h_mid)에서 0
        w_sky = smoothstep(h_mid, h_top, height_lut)

        # ground: 하부(h_bot)에서 1, 중간(h_mid)에서 0, 하부일수록 빠르게 증가
        w_ground = smoothstep(h_mid, h_bot, height_lut) ** 1.5

        return w_sky, w_ground

    @classmethod
    def default(cls) -> "BoothConfig":
        """Canon R100 + RF 35mm f/1.4 기본 포토부스 설정."""
        return cls()
