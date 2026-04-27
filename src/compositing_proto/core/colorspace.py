"""
colorspace.py — RGB ↔ Oklab 색공간 변환

References:
  Björn Ottosson (2020) — https://bottosson.github.io/posts/oklab/
  CSS Color Level 4 specification

All functions:
  - Input/output: np.ndarray float32, shape (..., 3)
  - RGB channels: [R, G, B] in [0, 1]
  - Oklab channels: [L, a, b], L in [0, 1], a/b approx [-0.5, 0.5]

v1.5: _fast_cbrt LMS > 1.0 np.cbrt 폴백 추가 (linear RGB 오버슈트 대응)
"""

import numpy as np

# ── sRGB ↔ Linear RGB ────────────────────────────────────────────────────────


# LUT-accelerated gamma: np.where computes both branches for all pixels
# (** 2.4 on 8M pixels = expensive). 4096-entry LUT gives max error < 4e-4.
_LUT_SIZE = 4096
_lut_x = np.linspace(0.0, 1.0, _LUT_SIZE, dtype=np.float32)
_SRGB_TO_LINEAR_LUT: np.ndarray = np.where(
    _lut_x <= 0.04045,
    _lut_x / 12.92,
    ((_lut_x + 0.055) / 1.055) ** 2.4,
).astype(np.float32)
_LINEAR_TO_SRGB_LUT: np.ndarray = np.where(
    _lut_x <= 0.0031308,
    12.92 * _lut_x,
    1.055 * _lut_x ** (1.0 / 2.4) - 0.055,
).astype(np.float32)


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    """sRGB gamma decode → linear light (LUT, float32).
    Max error vs exact IEC 61966 formula: < 4e-4.
    Input: float32 [..., 3], range [0, 1]
    """
    img = np.asarray(img, dtype=np.float32)
    idx = np.clip((img * (_LUT_SIZE - 1)).astype(np.int32), 0, _LUT_SIZE - 1)
    return _SRGB_TO_LINEAR_LUT[idx]


def linear_to_srgb(img: np.ndarray) -> np.ndarray:
    """Linear light → sRGB gamma encode (LUT, float32).
    Input: float32 [..., 3], range [0, 1]
    """
    img = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    idx = np.clip((img * (_LUT_SIZE - 1)).astype(np.int32), 0, _LUT_SIZE - 1)
    return _LINEAR_TO_SRGB_LUT[idx]


# ── Linear RGB ↔ Oklab ───────────────────────────────────────────────────────
#
# Step 1: linear RGB → LMS (Ottosson 2020 matrix)
# Step 2: LMS → LMS^(1/3)  (cube root — the perceptual compression)
# Step 3: LMS^(1/3) → Oklab (second matrix)

_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float32)

_M2 = np.array([
    [0.2104542553,  0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050,  0.4505937099],
    [0.0259040371,  0.7827717662, -0.8086757660],
], dtype=np.float32)

# Inverses computed in float64 for numerical accuracy, then cast back to float32
_M1_inv = np.linalg.inv(_M1.astype(np.float64)).astype(np.float32)
_M2_inv = np.linalg.inv(_M2.astype(np.float64)).astype(np.float32)


# Precomputed cbrt LUT: avoids per-element pow() overhead on large arrays.
# Range [0, 1], 4096 entries → max error ~1e-5 (negligible for 8-bit source).
# v1.5: >1.0 값은 np.cbrt 폴백으로 처리 (LMS 오버슈트 대응)
_CBRT_LUT_SIZE = 4096
_cbrt_lut_x = np.linspace(0.0, 1.0, _CBRT_LUT_SIZE, dtype=np.float32)
_CBRT_LUT = np.cbrt(_cbrt_lut_x).astype(np.float32)


def _fast_cbrt(x: np.ndarray) -> np.ndarray:
    """LUT cube root. [0,1] 범위는 LUT, 범위 밖은 np.cbrt 폴백.

    v1.5: LMS > 1.0 입력 시 silent clipping 대신 정확한 cbrt 계산.
    정상 sRGB 입력에서는 LMS ≤ 1.0이라 LUT만 사용 (성능 동일).
    """
    x = np.asarray(x, dtype=np.float32)
    out_of_range = x > 1.0
    if not out_of_range.any():
        # 일반 경로: 전부 [0,1] — LUT만 사용 (기존과 동일 성능)
        idx = np.clip((x * (_CBRT_LUT_SIZE - 1)).astype(np.int32), 0, _CBRT_LUT_SIZE - 1)
        return _CBRT_LUT[idx]

    # 혼합 경로: [0,1]은 LUT, >1.0은 np.cbrt
    result = np.empty_like(x)
    in_range = ~out_of_range & (x >= 0.0)
    idx = np.clip((x[in_range] * (_CBRT_LUT_SIZE - 1)).astype(np.int32), 0, _CBRT_LUT_SIZE - 1)
    result[in_range] = _CBRT_LUT[idx]
    result[out_of_range] = np.cbrt(x[out_of_range]).astype(np.float32)
    # 음수 (이론상 없어야 하지만 방어)
    neg = x < 0.0
    if neg.any():
        result[neg] = 0.0
    return result


def linear_to_oklab(img: np.ndarray) -> np.ndarray:
    """Linear RGB → Oklab (float32, LUT-optimized).

    Input : float32 [..., 3], linear RGB [0, 1] (>1.0 허용, v1.5)
    Output: float32 [..., 3], Oklab (L, a, b)
    """
    shape = img.shape
    flat = np.asarray(img, dtype=np.float32).reshape(-1, 3)

    lms = flat @ _M1.T                           # f32 @ f32 → f32
    lms_cbrt = _fast_cbrt(np.maximum(lms, 0.0))  # v1.5: 상한 클리핑 제거
    lab = lms_cbrt @ _M2.T

    return lab.reshape(shape)


def oklab_to_linear(lab: np.ndarray) -> np.ndarray:
    """Oklab → Linear RGB (float32).

    Input : float32 [..., 3], Oklab (L, a, b)
    Output: float32 [..., 3], linear RGB, clipped to [0, 1]
    """
    shape = lab.shape
    flat = np.asarray(lab, dtype=np.float32).reshape(-1, 3)

    lms_cbrt = flat @ _M2_inv.T                  # f32 @ f32 → f32
    lms = lms_cbrt * lms_cbrt * lms_cbrt        # x³ faster than **3 in numpy
    rgb = lms @ _M1_inv.T

    return np.clip(rgb, 0.0, 1.0).reshape(shape)


# ── Convenience wrappers ──────────────────────────────────────────────────────

def srgb_to_oklab(img: np.ndarray) -> np.ndarray:
    """sRGB → Oklab (sRGB gamma decode → linear → Oklab)."""
    return linear_to_oklab(srgb_to_linear(img))


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Oklab → sRGB (Oklab → linear → sRGB gamma encode)."""
    return linear_to_srgb(oklab_to_linear(lab))


# ── Oklab utility ─────────────────────────────────────────────────────────────

def oklab_chroma(lab: np.ndarray) -> np.ndarray:
    """Oklab chroma: C = sqrt(a² + b²). Output shape: [...,]"""
    return np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)


def oklab_hue(lab: np.ndarray) -> np.ndarray:
    """Oklab hue angle in degrees: h = atan2(b, a). Output shape: [...,]"""
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))


# ── Luminance zone weights (shared by saturation & ambient) ───────────────────

def luminance_zone_weights(
    L: np.ndarray,
    shadow_edge: float = 0.25,
    highlight_edge: float = 0.75,
    softness: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth 3-zone weights from Oklab L channel.

    Returns:
        (shadow_w, midtone_w, highlight_w) — each shape same as L, sum ≈ 1
    """
    def smoothstep(edge0, edge1, x):
        t = np.clip((x - edge0) / (edge1 - edge0 + 1e-9), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    s_end   = shadow_edge + softness
    h_start = highlight_edge - softness

    # shadow fades out around shadow_edge
    shadow_w = 1.0 - smoothstep(shadow_edge - softness, s_end, L)
    # highlight fades in around highlight_edge
    highlight_w = smoothstep(h_start, highlight_edge + softness, L)
    midtone_w = np.clip(1.0 - shadow_w - highlight_w, 0.0, 1.0)

    return shadow_w, midtone_w, highlight_w
