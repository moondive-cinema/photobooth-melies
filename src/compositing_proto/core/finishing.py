"""
finishing.py — Post-composite 마감 처리

8번: Grain matching — BG 노이즈를 FG에 이식 ("합성 느낌" 제거)
10번: Zone LUT — shadow/midtone/highlight 별도 tone 커브 → 가중합

처리 순서 (compositor 마지막):
    composite → apply_zone_lut → apply_grain → 최종 출력

8번 Grain (v1.5 개선: luminance-dependent):
    BG에서 zone별 고주파 residual 추정 → zone별 noise_sigma
    composite의 luminance에 따라 spatially varying noise 추가
    전경 영역만 or 전체 (grain_fg_only 옵션)

10번 Zone LUT:
    기존 ToneCurvePreset.anchors = 기본 전체 커브
    shadow_anchors, highlight_anchors를 별도 정의하면
    shadow zone: lerp(base_lut, shadow_lut, zone_weight)
    highlight zone: lerp(base_lut, highlight_lut, zone_weight)
    → 더 세밀한 tone shaping without artifact
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import cv2
from scipy.interpolate import CubicSpline

from .colorspace import luminance_zone_weights


# ── Finishing Preset ──────────────────────────────────────────────────────────

@dataclass
class FinishingPreset:
    # ── 8번: Grain ───────────────────────────────────────────────────────────
    grain_enabled:  bool  = False
    grain_strength: float = 0.6    # BG noise sigma에 대한 배율 (1.0 = BG와 동일)
    grain_fg_only:  bool  = True   # True: 전경만, False: 전체 composite
    grain_luminance_only: bool = True  # True: 휘도만, False: RGB 모두

    # ── 10번: Zone LUT ───────────────────────────────────────────────────────
    zone_lut_enabled: bool = False
    shadow_anchors:    Optional[list] = None
    highlight_anchors: Optional[list] = None
    zone_lut_influence: float = 0.8


# ── Grain matching (v1.5: luminance-dependent) ───────────────────────────────

def apply_grain(
    result_srgb: np.ndarray,   # HxWx3 float32 sRGB [0,1]
    bg_srgb:     np.ndarray,   # HxWx3 — noise 추정 소스
    alpha:        np.ndarray,  # HxW float [0,1]
    preset:       FinishingPreset,
    rng_seed:     int = 0,
) -> np.ndarray:
    """BG noise를 추정해 composite에 luminance-dependent grain을 추가.

    v1.5 개선:
        실제 센서 노이즈는 photon shot noise 특성상 어두운 영역에서 강하고
        밝은 영역에서 약함. Zone별(shadow/midtone/highlight) noise sigma를
        별도 측정하여 composite의 luminance에 따라 spatially varying noise 생성.

    grain_fg_only=True 시 alpha로 mask: 배경은 이미 실제 노이즈 포함.
    """
    if not preset.grain_enabled or preset.grain_strength <= 0.0:
        return result_srgb.copy()

    # BG zone별 noise 추정
    bg_blur   = cv2.GaussianBlur(bg_srgb.astype(np.float32), (0,0), sigmaX=1.5)
    residual  = bg_srgb.astype(np.float32) - bg_blur

    # BG luminance (간이: sRGB weighted average)
    bg_lum = 0.2126 * bg_srgb[..., 0] + 0.7152 * bg_srgb[..., 1] + 0.0722 * bg_srgb[..., 2]
    bg_lum = bg_lum.astype(np.float32)

    shadow_w, midtone_w, highlight_w = luminance_zone_weights(bg_lum)

    # zone별 noise sigma 측정 (residual의 std)
    residual_mag = np.sqrt(np.mean(residual**2, axis=-1))   # HxW RMS per pixel

    def _zone_sigma(zone_w: np.ndarray) -> float:
        mask = zone_w > 0.5
        if mask.sum() < 50:
            return 0.0
        return float(np.std(residual_mag[mask]))

    sigma_shadow    = _zone_sigma(shadow_w)    * preset.grain_strength
    sigma_midtone   = _zone_sigma(midtone_w)   * preset.grain_strength
    sigma_highlight = _zone_sigma(highlight_w) * preset.grain_strength

    # 모든 zone에서 noise가 미미하면 스킵
    max_sigma = max(sigma_shadow, sigma_midtone, sigma_highlight)
    if max_sigma < 1e-4:
        return result_srgb.copy()

    # Composite luminance로 zone weight 계산
    comp_lum = (0.2126 * result_srgb[..., 0]
                + 0.7152 * result_srgb[..., 1]
                + 0.0722 * result_srgb[..., 2]).astype(np.float32)
    c_shadow_w, c_midtone_w, c_highlight_w = luminance_zone_weights(comp_lum)

    # spatially varying sigma
    sigma_map = (c_shadow_w    * sigma_shadow
                 + c_midtone_w   * sigma_midtone
                 + c_highlight_w * sigma_highlight).astype(np.float32)   # HxW

    rng   = np.random.default_rng(rng_seed)
    H, W  = result_srgb.shape[:2]

    # unit normal noise → sigma_map으로 스케일
    if preset.grain_luminance_only:
        noise_unit = rng.standard_normal((H, W)).astype(np.float32)
        noise = noise_unit * sigma_map
        grain = np.stack([noise, noise, noise], axis=-1)
    else:
        noise_unit = rng.standard_normal((H, W, 3)).astype(np.float32)
        grain = noise_unit * sigma_map[..., np.newaxis]

    if preset.grain_fg_only:
        grain = grain * alpha[..., np.newaxis]

    return np.clip(result_srgb + grain, 0.0, 1.0).astype(np.float32)


# ── Zone LUT ──────────────────────────────────────────────────────────────────

def apply_zone_lut(
    fg_oklab:   np.ndarray,
    skin_mask:  np.ndarray,
    base_anchors: list,
    preset:     FinishingPreset,
    skin_damping: float = 0.4,
) -> np.ndarray:
    """Zone별 별도 tone 커브를 기본 커브와 가중합."""
    if not preset.zone_lut_enabled:
        return fg_oklab.copy()
    if preset.shadow_anchors is None and preset.highlight_anchors is None:
        return fg_oklab.copy()

    result = fg_oklab.copy()
    L      = result[..., 0]

    shadow_w, midtone_w, highlight_w = luminance_zone_weights(L)

    base_lut_x, base_lut_y = _build_lut(base_anchors)
    L_base  = np.interp(L, base_lut_x, base_lut_y).astype(np.float32)

    L_final = L_base.copy()

    if preset.shadow_anchors is not None:
        shad_lut_x, shad_lut_y = _build_lut(preset.shadow_anchors)
        L_shadow = np.interp(L, shad_lut_x, shad_lut_y).astype(np.float32)
        L_final  = L_final + (L_shadow - L_base) * shadow_w * preset.zone_lut_influence

    if preset.highlight_anchors is not None:
        high_lut_x, high_lut_y = _build_lut(preset.highlight_anchors)
        L_high  = np.interp(L, high_lut_x, high_lut_y).astype(np.float32)
        L_final = L_final + (L_high - L_base) * highlight_w * preset.zone_lut_influence

    delta       = L_final - L_base
    damping_map = 1.0 - skin_mask * skin_damping
    L_out       = L_base + delta * damping_map

    result[..., 0] = np.clip(L_out, 0.0, 1.0)
    return result


def _build_lut(anchors: list, resolution: int = 4096) -> tuple:
    anchors = sorted(anchors, key=lambda p: p[0])
    xs = np.array([p[0]/255.0 for p in anchors], dtype=np.float64)
    ys = np.array([p[1]/255.0 for p in anchors], dtype=np.float64)
    cs    = CubicSpline(xs, ys)
    lut_x = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    lut_y = np.clip(cs(lut_x), 0.0, 1.0).astype(np.float32)
    return lut_x, lut_y
