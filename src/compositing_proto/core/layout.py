"""layout.py — Stage 2: Spatial Layout (v1.6 Phase 7).

Resolution-independent canvas + FG transform + optional FG overlay.

설계 원칙
---------
- Pure function. 호출자가 캐싱 자유.
- 비파괴: 입력 배열 변경 안 함, 새 배열 반환 (단 identity skip path는 input 그대로 반환).
- Default = identity. canvas_fit="bg" + BG/FG shape 동일 + translate=(0,0) + scale=1.0
  + overlay_enabled=False ⇒ 입력이 출력과 byte-identical.
- 정규화 좌표 (canvas 비율) — resolution-independent.

설계 결정 (phase7_compositor_spec §2.4, §2.5, §4.1)
--------------------------------------------------
- fg_translate_norm: 캔버스 너비/높이 대비 비율. (0.05, 0.0) = 5% 우측 이동.
- fg_anchor: FG의 어느 점을 anchor로 두고 transform할지. (0.5, 0.5)=중심.
- canvas_fit="bg" → canvas size = bg.shape. FG가 BG에 다른 shape이면 transform.
- canvas_fit="fg" → canvas size = fg.shape. BG는 cover로 채움.
- canvas_fit="explicit" → canvas_size 명시.
- Cover policy: BG 비율 유지하며 채움, 일부 잘림 가능.
- borderValue=0: FG 영역 밖 alpha=0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Preset
# ---------------------------------------------------------------------------


@dataclass
class LayoutPreset:
    """Stage 2 layout preset.

    Resolution-independent design — translate는 정규화 좌표 (canvas 비율).
    Default = identity (BG/FG shape 동일 시 입력 그대로 통과).

    canvas_fit:
      "bg":          canvas size = bg.shape (default). BG/FG 같은 shape이면 transform 없이 통과.
      "fg":          canvas size = fg.shape. BG는 비율 유지 cover (일부 잘릴 수 있음).
      "fg_stretch": canvas size = fg.shape. BG는 비율 무시 stretch resize (cv2.INTER_AREA).
                     preview_phase3 baseline 호환 + 부스 환경 (BG가 사진이 아니라 stretch 허용).
                     Linear RGB 도메인에서 호출되면 LUT 왕복 회피 가능.
      "explicit":    canvas_size 명시.
    """

    # Canvas
    canvas_fit: Literal["bg", "fg", "fg_stretch", "explicit"] = "bg"
    canvas_size: tuple[int, int] | None = None  # (H, W). canvas_fit="explicit"일 때만.

    # FG transform (정규화 좌표)
    fg_translate_norm: tuple[float, float] = (0.0, 0.0)
    fg_scale: float = 1.0
    fg_anchor: tuple[float, float] = (0.5, 0.5)
    fg_resample: Literal["bilinear", "lanczos"] = "bilinear"

    # FG overlay (v1.6: single overlay, simple alpha over)
    overlay_enabled: bool = False
    overlay_translate_norm: tuple[float, float] = (0.0, 0.0)
    overlay_scale: float = 1.0
    overlay_anchor: tuple[float, float] = (0.5, 0.5)
    overlay_resample: Literal["bilinear", "lanczos"] = "bilinear"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resample_flag(mode: str) -> int:
    if mode == "bilinear":
        return cv2.INTER_LINEAR
    if mode == "lanczos":
        return cv2.INTER_LANCZOS4
    raise ValueError(f"Unknown resample mode: {mode!r}")


def _norm_to_px(
    translate_norm: tuple[float, float], canvas_h: int, canvas_w: int
) -> tuple[float, float]:
    """정규화 좌표를 픽셀 좌표로 변환. round 하지 않고 float로 유지 (warpAffine은 float 허용)."""
    tx_norm, ty_norm = translate_norm
    return (float(tx_norm * canvas_w), float(ty_norm * canvas_h))


def _build_affine_matrix(
    src_h: int,
    src_w: int,
    scale: float,
    anchor: tuple[float, float],
    translate_px: tuple[float, float],
) -> np.ndarray:
    """anchor 기준 scale + translate 변환 행렬. spec §4.1.5."""
    cx = float(anchor[0]) * src_w
    cy = float(anchor[1]) * src_h
    tx_px, ty_px = translate_px
    return np.array(
        [
            [scale, 0.0, tx_px + cx - cx * scale],
            [0.0, scale, ty_px + cy - cy * scale],
        ],
        dtype=np.float32,
    )


def _is_identity_transform(
    translate_norm: tuple[float, float],
    scale: float,
    eps: float = 1e-9,
) -> bool:
    return (
        abs(translate_norm[0]) < eps
        and abs(translate_norm[1]) < eps
        and abs(scale - 1.0) < eps
    )


def _cover_resize(
    img: np.ndarray, target_h: int, target_w: int
) -> np.ndarray:
    """비율 유지하며 (target_h, target_w)를 채움, 가운데 crop.

    img가 이미 정확히 target shape이면 input을 그대로 반환 (identity).

    Interpolation은 scale factor 기반 자동 선택:
      - downscale (scale < 1.0): cv2.INTER_AREA — aliasing 회피.
      - upscale (scale >= 1.0): cv2.INTER_LINEAR — 적당한 부드러움.
    fg_stretch 분기와 일관된 정책 (downscale 표준 INTER_AREA).
    """
    h, w = img.shape[:2]
    if h == target_h and w == target_w:
        return img
    scale = max(target_w / w, target_h / h)
    flag = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    new_w = max(int(round(w * scale)), target_w)
    new_h = max(int(round(h * scale)), target_h)
    resized = cv2.resize(img, (new_w, new_h), interpolation=flag)
    # Center crop
    y0 = (new_h - target_h) // 2
    x0 = (new_w - target_w) // 2
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def _resolve_canvas_size(
    preset: LayoutPreset, fg_h: int, fg_w: int, bg_h: int, bg_w: int
) -> tuple[int, int]:
    """preset.canvas_fit 정책에 따라 canvas (H, W) 결정."""
    if preset.canvas_fit == "bg":
        return bg_h, bg_w
    if preset.canvas_fit in ("fg", "fg_stretch"):
        return fg_h, fg_w
    if preset.canvas_fit == "explicit":
        if preset.canvas_size is None:
            raise ValueError(
                "canvas_fit='explicit' requires canvas_size=(H, W)"
            )
        return int(preset.canvas_size[0]), int(preset.canvas_size[1])
    raise ValueError(f"Unknown canvas_fit: {preset.canvas_fit!r}")


def _apply_fg_transform(
    fg: np.ndarray,
    alpha: np.ndarray,
    skin_mask: np.ndarray | None,
    canvas_h: int,
    canvas_w: int,
    preset: LayoutPreset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """FG/alpha/skin_mask에 동일 affine transform 적용 (cv2.warpAffine)."""
    src_h, src_w = fg.shape[:2]
    translate_px = _norm_to_px(preset.fg_translate_norm, canvas_h, canvas_w)
    M = _build_affine_matrix(
        src_h, src_w, preset.fg_scale, preset.fg_anchor, translate_px
    )
    flag = _resample_flag(preset.fg_resample)
    fg_out = cv2.warpAffine(
        fg, M, (canvas_w, canvas_h), flags=flag, borderValue=0
    )
    alpha_out = cv2.warpAffine(
        alpha, M, (canvas_w, canvas_h), flags=flag, borderValue=0
    )
    skin_out: np.ndarray | None = None
    if skin_mask is not None:
        skin_out = cv2.warpAffine(
            skin_mask, M, (canvas_w, canvas_h), flags=flag, borderValue=0
        )
    return fg_out, alpha_out, skin_out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def apply(
    fg: np.ndarray,
    alpha: np.ndarray,
    skin_mask: np.ndarray | None,
    bg: np.ndarray,
    preset: LayoutPreset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Stage 2 main: canvas 정규화 + FG transform.

    Returns: (fg_aligned, alpha_aligned, skin_mask_aligned, bg_aligned).

    Identity skip path (default 시나리오):
      canvas_fit="bg" + bg.shape[:2] == fg.shape[:2] + identity transform
      → 입력 배열 그대로 반환 (cv2.warpAffine 호출 없음).
    """
    fg_h, fg_w = fg.shape[:2]
    bg_h, bg_w = bg.shape[:2]
    canvas_h, canvas_w = _resolve_canvas_size(preset, fg_h, fg_w, bg_h, bg_w)

    is_identity_xform = _is_identity_transform(
        preset.fg_translate_norm, preset.fg_scale
    )

    # ── Identity skip path ─────────────────────────────────────────────────
    if (
        preset.canvas_fit == "bg"
        and (bg_h, bg_w) == (fg_h, fg_w)
        and is_identity_xform
    ):
        return fg, alpha, skin_mask, bg

    # ── BG: canvas 크기에 맞춤 ────────────────────────────────────────────
    if (bg_h, bg_w) == (canvas_h, canvas_w):
        bg_out = bg
    elif preset.canvas_fit == "fg_stretch":
        # 비율 무시 stretch resize. INTER_AREA는 downscale 시 표준 (LUT 왕복
        # 회피용 — Linear RGB 도메인에서 호출되면 baseline preview_phase3와
        # byte-identical).
        bg_out = cv2.resize(
            bg, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA
        )
    else:
        bg_out = _cover_resize(bg, canvas_h, canvas_w)

    # ── FG: anchor 기준 affine transform ───────────────────────────────────
    if (fg_h, fg_w) == (canvas_h, canvas_w) and is_identity_xform:
        fg_out, alpha_out = fg, alpha
        skin_out = skin_mask
    else:
        fg_out, alpha_out, skin_out = _apply_fg_transform(
            fg, alpha, skin_mask, canvas_h, canvas_w, preset
        )

    return fg_out, alpha_out, skin_out, bg_out


def apply_overlay(
    composite: np.ndarray,
    composite_alpha: np.ndarray,
    overlay: np.ndarray | None,
    overlay_alpha: np.ndarray | None,
    preset: LayoutPreset,
) -> tuple[np.ndarray, np.ndarray]:
    """Stage 3 끝에 호출 — 인물 합성 결과 위에 overlay alpha over.

    Skip path: preset.overlay_enabled=False 또는 overlay=None
    → composite, composite_alpha 그대로 반환.

    Overlay는 인물보다 앞에 위치하는 element (잎, 액자, 자연 element 등):
    final = overlay * overlay_alpha + composite * (1 - overlay_alpha)
    final_alpha = overlay_alpha + composite_alpha * (1 - overlay_alpha)
    """
    if (
        not preset.overlay_enabled
        or overlay is None
        or overlay_alpha is None
    ):
        return composite, composite_alpha

    canvas_h, canvas_w = composite.shape[:2]
    src_h, src_w = overlay.shape[:2]

    translate_px = _norm_to_px(preset.overlay_translate_norm, canvas_h, canvas_w)
    M = _build_affine_matrix(
        src_h, src_w, preset.overlay_scale, preset.overlay_anchor, translate_px
    )
    flag = _resample_flag(preset.overlay_resample)
    overlay_xf = cv2.warpAffine(
        overlay, M, (canvas_w, canvas_h), flags=flag, borderValue=0
    )
    overlay_a_xf = cv2.warpAffine(
        overlay_alpha, M, (canvas_w, canvas_h), flags=flag, borderValue=0
    )

    overlay_premul = overlay_xf * overlay_a_xf[..., np.newaxis]
    inv_a = 1.0 - overlay_a_xf
    final = overlay_premul + composite * inv_a[..., np.newaxis]
    final_alpha = overlay_a_xf + composite_alpha * inv_a
    return final.astype(np.float32), final_alpha.astype(np.float32)
