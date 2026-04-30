"""tone_match.py — Single mid anchor exposure matching with key dampening.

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
- FG 노출 키 dampening — fg.L_mid이 normal-key 영역(0.6 근처)에서
  멀어질수록 정합 감쇄. 사진의 의도된 노출 키를 보존하고 normal-key
  인물에만 자연 정합 적용. log_01/log_02 데이터 검증 결과 기반.
- skin_damping 없음 (Phase 2 후속 결정).
- a, b 변경 없음 (cast_match 책임).
- atmospheric perspective 없음 (v1.6 스코프 외).
"""

from dataclasses import dataclass

import numpy as np

from .color_analysis import BgColorAnalysis, FgColorAnalysis


# ---------------------------------------------------------------------------
# Module constants — FG 노출 키 dampening
# ---------------------------------------------------------------------------

# Reinhard 2002 / Zone System: face skin이 Zone V~VI (~0.5~0.7 Oklab L)에 위치할 때
# 적정 노출. 0.6은 normal-key 인물의 face L 근사값.
KEY_TARGET = 0.6           # TODO: 검증 후 조정 (예상값)
# Gaussian falloff σ. distance σ에서 weight ≈ 0.37, 2σ에서 ≈ 0.018.
KEY_FALLOFF_SIGMA = 0.10   # TODO: 검증 후 조정 (예상값)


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
    """FG의 Oklab L 채널을 BG mid 위치로 단일 shift (key dampening 적용).

    인물 dynamic range는 절대 보존 (clipping 발생 영역만 손실).
    Reinhard 2002 mid-gray key 사상.

    Args:
        fg_oklab: shape (H, W, 3), Oklab.
        fg_analysis: FG percentile (L_mid 사용).
        bg_analysis: BG percentile (L_mid 사용. 다른 5-point 필드는 미사용).
        preset: ToneMatchPreset.

    동작:
    - FG L_mid가 KEY_TARGET (0.6) 근처면 단순 mid shift로 BG에 자연 정합.
    - FG L_mid가 KEY_TARGET에서 멀어지면 (high/low-key 사진) 정합 강도가
      Gaussian으로 감쇄하여 의도된 노출 키를 보존.
    - 적용 강도 = match_strength × exp(-(distance/SIGMA)^2)
      여기서 distance = |fg.L_mid - KEY_TARGET|.

    Returns:
        새 배열 (비파괴), shape/dtype 보존. L만 변경, a/b 보존.
    """
    if preset.match_strength <= 0.0:
        return fg_oklab.copy()

    # FG 노출 키 dampening — KEY_TARGET 근처는 자연 정합, 멀수록 정합 감쇄.
    # 의도는 high/low-key 사진(FG L_mid가 0.6에서 먼 경우)이 BG mid에 끌려
    # 맞춰져 의도를 파괴하는 것 방지.
    distance = abs(fg_analysis.L_mid - KEY_TARGET)
    key_weight = float(np.exp(-(distance / KEY_FALLOFF_SIGMA) ** 2))

    effective = preset.match_strength * key_weight
    if effective < 1e-4:
        return fg_oklab.copy()

    bg_key = bg_analysis.L_mid
    mid_shift = bg_key - fg_analysis.L_mid

    L = fg_oklab[..., 0]
    L_out = np.clip(L + mid_shift * effective, 0.0, 1.0)

    result = fg_oklab.copy()
    result[..., 0] = L_out.astype(fg_oklab.dtype)
    return result
