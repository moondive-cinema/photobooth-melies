"""tone_match.py — Single mid anchor exposure matching.

FG의 Oklab L 채널을 BG의 mid (median) 위치로 시프트. 인물 dynamic range
및 contrast 곡률 자체는 보존. Reinhard 2002 (Photographic Tone Reproduction)
의 Zone System 기반 mid-gray key 사상 차용.

설계 원칙
---------
- Pure function. 호출자가 캐싱 자유.
- 비파괴: 입력 배열 변경 안 함, 새 배열 반환.
- L만 변경. a, b 채널은 bit-exact 보존 (hue 보존).
- 단일 mid shift — 인물 dynamic range / contrast 100% 보존.

설계 결정
---------
- 5-point PCHIP full curve match 폐기 — 합성 단계는 노출 정합만 담당.
  컨트라스트/scene key 적응은 후행 단계 (BG scene key 분류 + Look 모드)로 분리.
- skin_damping 없음 (Phase 2 후속 결정).
- a, b 변경 없음 (cast_match 책임).
- atmospheric perspective 없음 (v1.6 스코프 외).
"""

from dataclasses import dataclass

import numpy as np

from .color_analysis import BgColorAnalysis, FgColorAnalysis


# ---------------------------------------------------------------------------
# Preset
# ---------------------------------------------------------------------------


@dataclass
class ToneMatchPreset:
    """tone_match 프리셋.

    Attributes:
        match_strength: 0.0 = identity (skip), 1.0 = 완전 mid 정합.
            검증 후 default 확정 필요.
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
    """FG의 Oklab L 채널을 BG mid 위치로 단일 shift.

    인물 dynamic range는 절대 보존 (clipping 발생 영역만 손실).
    Reinhard 2002 mid-gray key 사상.

    Args:
        fg_oklab: shape (H, W, 3), Oklab.
        fg_analysis: FG percentile (L_mid 사용).
        bg_analysis: BG percentile (L_mid 사용. 다른 5-point 필드는 미사용).
        preset: ToneMatchPreset.

    Returns:
        새 배열 (비파괴), shape/dtype 보존. L만 변경, a/b 보존.
    """
    if preset.match_strength <= 0.0:
        return fg_oklab.copy()

    # BG key (Reinhard mid-gray anchor): L_mid (= p50, median) 사용.
    # 원시 표준은 log-average지만 Oklab L (perceptual scale) + LDR sRGB
    # 환경에서 median이 outlier (e.g. 실내 창밖 1.0 clipping)에 더 robust.
    # 후행 단계에서 robust statistics 비교 후 재선정 가능.
    bg_key = bg_analysis.L_mid

    # FG mid를 BG key에 정합. 단일 shift → dynamic range 절대 보존.
    mid_shift = bg_key - fg_analysis.L_mid

    L = fg_oklab[..., 0]
    L_out = L + mid_shift * preset.match_strength
    L_out = np.clip(L_out, 0.0, 1.0)

    result = fg_oklab.copy()
    result[..., 0] = L_out.astype(fg_oklab.dtype)
    return result
