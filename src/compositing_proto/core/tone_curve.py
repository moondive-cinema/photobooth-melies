"""
tone_curve.py — Layer 1: 톤커브 매칭 + BG-conditioned bias

v1.0: 5-point spline LUT
v1.1: CubicSpline not-a-knot + 4096-entry float LUT
v1.2: BG-conditioned bias (Group A)
      - bg_ev_offset:         BG 평균 휘도 기반 exposure 보정 (anchor midtone shift)
      - bg_shadow_lift:       BG 하단 분포가 들려있을 때 shadow를 살짝 lift
      - bg_highlight_rolloff: BG 상단이 압축되어있을 때 highlight를 당김
      - bg_influence:         BG 조건 반영 강도 (0~1)

BG-conditioned 공식:
    anchors 수정: [0, Y_shadow + lift] [255, Y_high - rolloff]
    LUT 전체에 ev_offset 더함
    이후 기존 flow와 동일 (contrast_preserve, skin_damping)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline

from .colorspace import luminance_zone_weights


@dataclass
class ToneCurvePreset:
    type: Literal["A", "B", "C"] = "A"
    anchors: list[list[int]] = field(default_factory=lambda: [
        [0, 0], [64, 64], [128, 128], [192, 192], [255, 255]
    ])
    contrast_preserve: float = 0.7   # Type B만 사용

    # ── BG-conditioned bias (v1.2) ───────────────────────────────────────────
    # bg_analyzer.tone_curve_bias()가 계산한 값. 기본 0.0 = no BG conditioning.
    bg_ev_offset:         float = 0.0   # Oklab L 기준, -0.06 ~ +0.06
    bg_shadow_lift:       float = 0.0   # 0 ~ 0.08
    bg_highlight_rolloff: float = 0.0   # 0 ~ 0.08
    # 0 = 순수 앵커 기반, 1 = BG bias 완전 반영
    bg_influence: float = 0.0


def _build_lut(
    anchors: list[list[int]],
    resolution: int = 4096,
    bg_shadow_lift:       float = 0.0,
    bg_highlight_rolloff: float = 0.0,
    bg_influence:         float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """4096-entry float [0,1] LUT.

    BG bias가 있으면 toe/shoulder 앵커만 미세 조정.
    midtone 앵커는 건드리지 않아 FG 계조 구조 보존.
    """
    anchors = sorted(anchors, key=lambda p: p[0])

    if bg_influence > 0.0:
        # 첫 앵커(shadow): shadow_lift만큼 출력값 올림
        anchors[0] = [
            anchors[0][0],
            int(np.clip(anchors[0][1] + bg_shadow_lift * 255 * bg_influence, 0, 80))
        ]
        # 마지막 앵커(highlight): rolloff만큼 출력값 내림
        anchors[-1] = [
            anchors[-1][0],
            int(np.clip(anchors[-1][1] - bg_highlight_rolloff * 255 * bg_influence, 180, 255))
        ]

    xs = np.array([p[0] / 255.0 for p in anchors], dtype=np.float64)
    ys = np.array([p[1] / 255.0 for p in anchors], dtype=np.float64)

    cs    = CubicSpline(xs, ys)   # not-a-knot (default)
    lut_x = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    lut_y = np.clip(cs(lut_x), 0.0, 1.0).astype(np.float32)

    return lut_x, lut_y


def apply_tone_curve(
    fg_oklab: np.ndarray,
    skin_mask: np.ndarray,
    preset: ToneCurvePreset,
    skin_damping: float = 0.4,
) -> np.ndarray:
    """Oklab L 채널에만 적용. a, b 불변.

    BG-conditioned bias:
        1. toe/shoulder 앵커 미세 조정 → LUT에 반영
        2. ev_offset → LUT 적용 후 전역 L shift (shadow lift와 구분)
        skin_mask 영역은 모든 보정에서 감쇠 적용
    """
    result = fg_oklab.copy()
    L = result[..., 0]

    lut_x, lut_y = _build_lut(
        preset.anchors,
        bg_shadow_lift       = preset.bg_shadow_lift,
        bg_highlight_rolloff = preset.bg_highlight_rolloff,
        bg_influence         = preset.bg_influence,
    )

    L_corrected = np.interp(L, lut_x, lut_y).astype(np.float32)

    if preset.type == "B":
        L_corrected = (L_corrected * (1.0 - preset.contrast_preserve)
                       + L * preset.contrast_preserve)

    # ── BG EV offset (LUT 이후 전역 shift) ──────────────────────────────────
    if preset.bg_ev_offset != 0.0 and preset.bg_influence > 0.0:
        L_corrected = L_corrected + preset.bg_ev_offset * preset.bg_influence

    # ── delta + skin damping ─────────────────────────────────────────────────
    delta      = L_corrected - L
    damping_map = 1.0 - skin_mask * skin_damping
    L_final    = L + delta * damping_map

    result[..., 0] = np.clip(L_final, 0.0, 1.0)
    return result
