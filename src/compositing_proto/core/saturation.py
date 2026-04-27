"""
saturation.py — Layer 2: Luminance-dependent 채도 조정 + BG-conditioned scaling

v1.0: L 기반 zone scale
v1.1: skin 보호 추가
v1.2: BG-conditioned scale (Group A)
      - bg_shadow_scale / bg_midtone_scale / bg_highlight_scale: BG chroma 비율
      - bg_influence: BG 조건 반영 강도 (0=무시, 1=완전 반영)
      - 오프라인 분석(bg_analyzer.py)에서 계산, 프리셋에 저장
v1.5: skin_protection 부호 반전 버그 수정

BG-conditioned 공식:
    final_scale = zone_scale * lerp(1.0, bg_scale, bg_influence)
"""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from .colorspace import luminance_zone_weights


@dataclass
class SaturationPreset:
    # ── 기존 zone scale ──────────────────────────────────────────────────────
    shadow_scale:    float = 0.65
    midtone_scale:   float = 0.85
    highlight_scale: float = 1.0
    skin_protection: float = 0.6

    # ── BG-conditioned scale (v1.2) ──────────────────────────────────────────
    # bg_analyzer.saturation_scales()가 계산한 값. 기본 1.0 = no BG conditioning.
    bg_shadow_scale:    float = 1.0
    bg_midtone_scale:   float = 1.0
    bg_highlight_scale: float = 1.0
    # 0 = 순수 zone scale, 1 = BG 완전 반영.
    # 0.6: BG 문맥 반영하되 FG 고유 채도 구조 40% 보존
    bg_influence: float = 0.0   # 분석값이 있을 때만 0 이상 설정


def apply_saturation(
    fg_oklab: np.ndarray,
    skin_mask: np.ndarray,
    preset: SaturationPreset,
    skin_damping: float = 0.4,
) -> np.ndarray:
    """Scale Oklab chroma with luminance-zone weights, skin protection, BG conditioning.

    Hue angle은 a,b를 동일 배율로 곱하므로 수학적으로 정확히 보존.
    """
    result = fg_oklab.copy()
    L = result[..., 0]

    shadow_w, midtone_w, highlight_w = luminance_zone_weights(L)

    # ── 기본 zone scale map ─────────────────────────────────────────────────
    scale_map = (
        shadow_w    * preset.shadow_scale +
        midtone_w   * preset.midtone_scale +
        highlight_w * preset.highlight_scale
    )

    # ── BG-conditioned 보정 (v1.2) ──────────────────────────────────────────
    if preset.bg_influence > 0.0:
        bg_scale_map = (
            shadow_w    * preset.bg_shadow_scale +
            midtone_w   * preset.bg_midtone_scale +
            highlight_w * preset.bg_highlight_scale
        )
        # lerp: 0 → 기존 scale, 1 → bg_scale * 기존 scale
        scale_map = scale_map * (1.0 + preset.bg_influence * (bg_scale_map - 1.0))

    # ── Skin protection + damping ────────────────────────────────────────────
    # skin_protection: scale을 1.0 방향으로 당김 (변화 억제)
    #   scale < 1 (desaturation): adj > 1 → scale을 올려서 덜 줄임
    #   scale > 1 (boost):        adj < 1 → scale을 내려서 덜 키움
    # v1.5 fix: 부호 반전 버그 수정 (이전: -preset.skin_protection → 반대 방향 동작)
    skin_scale_adj = 1.0 + (1.0 - scale_map) * preset.skin_protection * skin_mask
    net_damping    = skin_mask * skin_damping
    final_scale    = scale_map * (1.0 - net_damping) + 1.0 * net_damping
    final_scale    = final_scale * skin_scale_adj

    result[..., 1] = result[..., 1] * final_scale
    result[..., 2] = result[..., 2] * final_scale

    return result
