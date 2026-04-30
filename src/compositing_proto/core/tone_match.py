"""tone_match.py — Oklab L 채널 5-point PCHIP tone matching.

FG의 Oklab L 채널을 BG anchor (5-point percentile)에 매핑.
a, b 채널은 보존 (hue 보존).

설계 원칙
---------
- Pure function. 호출자가 캐싱 자유 (preset baking, cache, recompute).
- 비파괴: 입력 배열 변경 안 함, 새 배열 반환.
- L만 변경. a, b 채널은 bit-exact 보존 (hue 보존).
- 5-point PCHIP monotonic spline — Resolve/Nuke/Photoshop curves 표준 매칭.

설계 결정
---------
- 3-point fallback 없음 (phase1_summary §2.3 격상 결정).
- skin_damping 없음 (Phase 2 후속 결정).
- a, b 변경 없음 (cast_match 책임, 본 모듈 hue 보존).
- atmospheric perspective 없음 (v1.6 스코프 외).
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from .color_analysis import BgColorAnalysis, FgColorAnalysis


# ---------------------------------------------------------------------------
# Internal constants
# ---------------------------------------------------------------------------

# Strict monotonic 보장용 epsilon. PCHIP은 src가 strictly increasing 요구.
# 1e-6은 Oklab L의 인지 가능 차이 임계 (~0.001) 대비 충분히 작음.
_MONOTONIC_EPS = 1e-6


# ---------------------------------------------------------------------------
# Preset
# ---------------------------------------------------------------------------


@dataclass
class ToneMatchPreset:
    """tone_match 프리셋.

    Attributes:
        match_strength: 0.0 = identity (skip), 1.0 = 완전 매칭.
            검증 후 default 확정 필요 (1.0 vs 0.7~0.85).
    """

    match_strength: float = 1.0  # TODO: 검증 후 default 확정 (예상값)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def apply_tone_match(
    fg_oklab: np.ndarray,
    fg_analysis: FgColorAnalysis,
    bg_analysis: BgColorAnalysis,
    preset: ToneMatchPreset,
) -> np.ndarray:
    """FG의 Oklab L 채널을 BG anchor에 PCHIP spline으로 매핑.

    Args:
        fg_oklab: shape (H, W, 3), Oklab. L=[0,1], a/b 일반적으로 [-0.4, 0.4].
        fg_analysis: FG 5-point L percentile.
        bg_analysis: BG 5-point L percentile (cast/chroma 필드는 미사용).
        preset: ToneMatchPreset.

    Returns:
        새 배열 (비파괴), shape/dtype 보존. L만 변경, a/b 보존.
    """
    if preset.match_strength <= 0.0:
        return fg_oklab.copy()

    src = np.array(
        [
            fg_analysis.L_black,
            fg_analysis.L_shadow,
            fg_analysis.L_mid,
            fg_analysis.L_highlight,
            fg_analysis.L_white,
        ],
        dtype=np.float64,
    )

    dst = np.array(
        [
            bg_analysis.L_black,
            bg_analysis.L_shadow,
            bg_analysis.L_mid,
            bg_analysis.L_highlight,
            bg_analysis.L_white,
        ],
        dtype=np.float64,
    )

    src = _enforce_strict_monotonic(src)
    dst = _enforce_strict_monotonic(dst)

    spline = PchipInterpolator(src, dst, extrapolate=True)

    L = fg_oklab[..., 0]
    L_mapped = spline(L)
    L_out = L * (1.0 - preset.match_strength) + L_mapped * preset.match_strength

    L_out = np.clip(L_out, 0.0, 1.0)

    result = fg_oklab.copy()
    result[..., 0] = L_out.astype(fg_oklab.dtype)
    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _enforce_strict_monotonic(arr: np.ndarray, eps: float = _MONOTONIC_EPS) -> np.ndarray:
    """비감소 → strictly increasing 변환.

    PCHIP API 요구사항. 단색 BG / 단색 FG에서 anchor가 같거나 역전될 수 있어
    필요. dst도 같은 처리를 하는 것은 "monotonic input → monotonic output"
    의미 보존을 위함.
    """
    out = arr.copy()
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + eps
    return out
