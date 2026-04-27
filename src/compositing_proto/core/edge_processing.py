"""
edge_processing.py — Layer 4: Edge Extend + Alpha Composite + Color Bleeding
                              + Directional Light Wrap + Edge Blur

처리 순서 (v1.5):
    0. Edge extend: 반투명 엣지의 FG RGB를 안쪽 불투명 색으로 확장 (spill 제거)
    1. Alpha composite (Porter-Duff over)
    2. Color bleeding: BG 색이 전경 안쪽 엣지로 스며듦 (optional)
    3. Light wrap: BG 색이 전경 바깥 엣지로 번짐 (screen blend + chroma-aware + directional)
    4. Edge blur: composite+wrap+bleed를 한 번에 smoothing

Light wrap vs Color bleeding:
    wrap:    alpha 바깥 엣지 → BG illumination이 실루엣 주변으로 번짐
    bleed:   alpha 안쪽 엣지 → 인접 배경 색이 피사체 엣지에 물듦 (local bounce)
    둘 다 edge 현상이지만 alpha 기준 방향이 반대.

수정 이력:
    v1.1 — 초기 구현 (edge blur → composite → wrap)
    v1.2 — 순서 수정 (composite → wrap → edge blur)
    v1.3 — screen blend (3-2), chroma-aware wrap (3-3)
    v1.4 — color bleeding 추가 (Group B, 9번)
    v1.5 — edge extend 추가, chroma_proxy 수정, directional wrap, bleed sigma 증가
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class LightWrapPreset:
    # ── Light wrap ────────────────────────────────────────────────────────────
    width_px:     int   = 8
    intensity:    float = 0.3
    edge_blur_px: float = 0.8
    screen_ratio: float = 0.65   # 0=additive, 1=screen
    chroma_damp:  float = 0.40   # 고채도 영역 wrap 억제

    # ── Directional wrap (v1.5) ────────────────────────────────────────────────
    # 주 광원 방향 벡터 (2D 정규화): None이면 전방향 균일
    # 예: backlit = (0.0, -0.3), side_left = (-0.5, 0.0)
    # 단위: wrap_width_px 대비 비율
    light_direction: Optional[Tuple[float, float]] = None

    # ── Color bleeding (v1.4) ─────────────────────────────────────────────────
    bleed_intensity: float = 0.0
    bleed_radius_px: int   = 4
    bleed_skin_damp: float = 0.6


def apply_light_wrap(
    fg_linear:  np.ndarray,              # HxWx3 linear RGB [0,1]
    bg_linear:  np.ndarray,              # HxWx3 linear RGB [0,1]
    alpha:      np.ndarray,              # HxW   float [0,1]
    preset:     LightWrapPreset,
    skin_mask:  Optional[np.ndarray] = None,
) -> np.ndarray:
    """순서: edge extend → composite → color bleeding → light wrap → edge blur"""

    # ── Step 0: Edge extend (spill decontamination, v1.5) ──────────────────
    fg_clean = _edge_extend(fg_linear, alpha)

    a3 = alpha[..., np.newaxis]

    # ── Step 1: Alpha composite ───────────────────────────────────────────────
    composite = fg_clean * a3 + bg_linear * (1.0 - a3)

    # ── Step 2: Color bleeding (v1.4, v1.5 sigma 수정) ────────────────────────
    if preset.bleed_intensity > 0.0:
        composite = _apply_color_bleed(
            composite, fg_clean, bg_linear, alpha,
            skin_mask, preset,
        )

    # ── Step 3: Light wrap (directional, v1.5) ─────────────────────────────
    if preset.intensity > 0.0:
        sigma     = max(preset.width_px / 3.0, 0.1)
        bg_blur   = cv2.GaussianBlur(bg_linear.astype(np.float32),
                                     ksize=(0,0), sigmaX=sigma, sigmaY=sigma)

        # directional shift: bg_blur를 광원 반대 방향으로 translate
        if preset.light_direction is not None:
            dx, dy = preset.light_direction
            shift_px_x = dx * preset.width_px
            shift_px_y = dy * preset.width_px
            M = np.float32([[1, 0, shift_px_x], [0, 1, shift_px_y]])
            H, W = bg_blur.shape[:2]
            bg_blur = cv2.warpAffine(bg_blur, M, (W, H),
                                     borderMode=cv2.BORDER_REFLECT_101)

        kernel        = np.ones((preset.width_px*2+1, preset.width_px*2+1), np.uint8)
        alpha_uint8   = (alpha * 255).astype(np.uint8)
        alpha_dilated = cv2.dilate(alpha_uint8, kernel, iterations=1) / 255.0
        wrap_band     = np.clip(alpha_dilated - alpha, 0.0, 1.0)

        # chroma-aware attenuation (v1.5: FG 내부 chroma 참조로 수정)
        if preset.chroma_damp > 0.0:
            chroma_attn = _chroma_attenuation(
                fg_linear, alpha, wrap_band, preset.chroma_damp
            )
        else:
            chroma_attn = 1.0

        wrap_layer = bg_blur * wrap_band[..., np.newaxis] * preset.intensity * chroma_attn

        # screen blend: composite + wrap*(1 - screen_ratio*composite)
        composite = composite + wrap_layer * (1.0 - preset.screen_ratio * composite)

    # ── Step 4: Edge blur ─────────────────────────────────────────────────────
    if preset.edge_blur_px > 0:
        composite = _edge_blur(composite, alpha, preset.edge_blur_px, preset.width_px)

    return np.clip(composite, 0.0, 1.0).astype(np.float32)


# ── Edge Extend (v1.5) ──────────────────────────────────────────────────────

def _edge_extend(
    fg_linear: np.ndarray,   # HxWx3
    alpha:     np.ndarray,   # HxW [0,1]
    erode_px:  int = 5,
) -> np.ndarray:
    """반투명 엣지의 FG RGB를 안쪽 불투명 영역의 색으로 확장.

    그레이 배경 촬영 시 반투명 엣지 픽셀의 RGB에는 촬영 배경색이 혼합되어 있음.
    새 배경 위에 composite 하면 desaturation fringe로 나타남.
    안쪽 불투명 픽셀의 색을 엣지로 "밀어내어" 이 잔여 spill을 제거.

    알고리즘:
        1. alpha > 0.9인 "안전한" 불투명 영역의 FG 색을 blur
        2. 반투명 엣지(alpha < 0.9)의 RGB를 blur된 내부 색으로 교체
        3. alpha 값에 따라 원본과 교체값을 lerp (alpha가 높을수록 원본 유지)
    """
    # 불투명 내부 마스크
    solid_mask = (alpha > 0.9).astype(np.float32)
    if solid_mask.sum() < 100:
        return fg_linear.copy()

    # 내부 색을 밀어냄: solid 영역의 FG만 남기고 blur
    fg_solid = fg_linear * solid_mask[..., np.newaxis]
    blur_sigma = max(erode_px * 2, 3)
    fg_pushed = cv2.GaussianBlur(fg_solid.astype(np.float32),
                                 (0,0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    mask_pushed = cv2.GaussianBlur(solid_mask,
                                   (0,0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    # 0으로 나누기 방지: mask_pushed로 정규화 → 내부 색의 확산
    safe_mask = np.maximum(mask_pushed, 1e-6)
    fg_extended = fg_pushed / safe_mask[..., np.newaxis]

    # 엣지 영역에서만 교체: alpha가 낮을수록 extended 색으로
    blend = np.clip(alpha / 0.9, 0.0, 1.0)[..., np.newaxis]
    result = fg_linear * blend + fg_extended * (1.0 - blend)

    # alpha = 0 영역은 어차피 composite에서 사라지므로 원본 유지
    zero_mask = (alpha < 1e-4)[..., np.newaxis]
    result = np.where(zero_mask, fg_linear, result)

    return np.clip(result, 0.0, 1.0).astype(np.float32)


# ── Chroma Attenuation (v1.5 수정) ───────────────────────────────────────────

def _chroma_attenuation(
    fg_linear:   np.ndarray,   # HxWx3
    alpha:       np.ndarray,   # HxW
    wrap_band:   np.ndarray,   # HxW
    chroma_damp: float,
) -> np.ndarray:
    """FG 내부 엣지의 chroma를 기반으로 wrap 감쇠 계산.

    v1.4까지의 버그: wrap band(alpha 바깥)에서 fg_linear를 직접 읽었음.
    alpha 바깥의 fg_linear는 원래 촬영 배경(그레이)이므로 의미 없는 chroma proxy.

    v1.5 수정: alpha 내부(>0.5)의 FG chroma를 측정하여
    erode된 내부 경계 색을 wrap band로 broadcast.
    """
    # FG 내부 엣지의 chroma 측정
    inner_mask = (alpha > 0.5).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inner_eroded = cv2.erode(inner_mask, kernel, iterations=1)
    border_band = np.clip(inner_mask.astype(np.float32) - inner_eroded.astype(np.float32),
                          0.0, 1.0)

    # 경계 띠의 FG chroma
    fg_max = fg_linear.max(axis=-1)
    fg_min = fg_linear.min(axis=-1)
    chroma_proxy_raw = (fg_max - fg_min) / np.maximum(fg_max, 1e-6)

    # border_band 영역의 chroma를 blur하여 wrap band로 확산
    chroma_weighted = chroma_proxy_raw * border_band
    chroma_blur = cv2.GaussianBlur(chroma_weighted.astype(np.float32),
                                   (0,0), sigmaX=5.0, sigmaY=5.0)
    border_blur = cv2.GaussianBlur(border_band.astype(np.float32),
                                   (0,0), sigmaX=5.0, sigmaY=5.0)
    chroma_proxy = chroma_blur / np.maximum(border_blur, 1e-6)

    chroma_attn = 1.0 - chroma_proxy * chroma_damp * wrap_band
    chroma_attn = np.clip(chroma_attn, 0.2, 1.0)[..., np.newaxis]
    return chroma_attn


# ── Color Bleeding ───────────────────────────────────────────────────────────

def _apply_color_bleed(
    composite:   np.ndarray,
    fg_linear:   np.ndarray,
    bg_linear:   np.ndarray,
    alpha:       np.ndarray,
    skin_mask:   Optional[np.ndarray],
    preset:      LightWrapPreset,
) -> np.ndarray:
    """Alpha 안쪽 엣지에 BG 색을 물들임.

    v1.5: bleed용 BG blur sigma를 충분히 크게 하여 dominant color에 수렴.
    복잡한 배경에서 local noise가 스며드는 문제 방지.
    """
    kernel_b    = np.ones((preset.bleed_radius_px*2+1,
                           preset.bleed_radius_px*2+1), np.uint8)
    alpha_uint8 = (alpha * 255).astype(np.uint8)
    alpha_eroded = cv2.erode(alpha_uint8, kernel_b, iterations=1) / 255.0

    bleed_band  = np.clip(alpha - alpha_eroded, 0.0, 1.0)

    if skin_mask is not None:
        bleed_gate = 1.0 - skin_mask * preset.bleed_skin_damp
        bleed_band = bleed_band * bleed_gate

    # v1.5: 충분히 큰 sigma → dominant color에 수렴
    sigma_b  = max(preset.bleed_radius_px * 3.0, 3.0)
    bg_soft  = cv2.GaussianBlur(bg_linear.astype(np.float32),
                                ksize=(0,0), sigmaX=sigma_b, sigmaY=sigma_b)

    bleed    = (bg_soft - composite) * bleed_band[..., np.newaxis] * preset.bleed_intensity
    return composite + bleed


# ── Edge Blur ────────────────────────────────────────────────────────────────

def _edge_blur(composite, alpha, sigma, wrap_width_px):
    """alpha 전환부 + wrap 밴드를 함께 smoothing."""
    blurred = cv2.GaussianBlur(composite.astype(np.float32),
                               ksize=(0,0), sigmaX=sigma, sigmaY=sigma)
    kernel        = np.ones((wrap_width_px*2+1, wrap_width_px*2+1), np.uint8)
    alpha_uint8   = (alpha*255).astype(np.uint8)
    alpha_dilated = cv2.dilate(alpha_uint8, kernel, iterations=1) / 255.0
    inner_edge = 1.0 - np.abs(alpha*2.0 - 1.0)
    outer_edge = np.clip(alpha_dilated - alpha, 0.0, 1.0)
    edge_w     = np.clip(inner_edge + outer_edge, 0.0, 1.0)[..., np.newaxis]
    return composite*(1.0-edge_w) + blurred*edge_w
