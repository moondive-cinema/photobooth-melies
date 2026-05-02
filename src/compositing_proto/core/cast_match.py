"""cast_match.py — Oklab a/b uniform cast matching.

FG의 Oklab a/b 채널에 luminance zone-weighted uniform cast 적용.
L 채널은 변경하지 않음. alpha 영역 인지로 cast 적용 약화.

v2 (260501): 알고리즘 자체는 그대로. preset.a/b 입력 결정 방식만
`compositing_proto.preset.cast_resolver.derive_bg_cast_for_match`로 이동.
v1처럼 BgColorAnalysis.cast_a/b를 직접 넣지 말고 helper 사용 권장 —
컬러풀한 BG에서 image-wide mean이 환경 cast가 아닌 BG 색조 자체를 반영해
인물 hue가 끌려가는 문제를 해소.

설계 원칙
---------
- Pure function. 호출자가 캐싱 자유.
- 비파괴: 입력 배열 변경 안 함, 새 배열 반환.
- a, b만 변경. L 채널은 bit-exact 보존 (anchor_match 책임).
- Zone-weighted strength — shadow 강하게, highlight 약하게 (ambient 본질).

설계 결정
---------
- skin_damping/skin_mask 인자 없음 (Phase 2 후속 결정, sub-mask 통합 후 도입).
- ambient/direct sub-cast, RGB zone cast 미사용 (단일 cast만 — Phase 2 범위).
- cast_confidence 가중 미사용 (의미 모호성 미해결, phase1_summary §4.1).
- chroma_variance 미사용.
"""

from dataclasses import dataclass

import numpy as np

from .colorspace import luminance_zone_weights


# ---------------------------------------------------------------------------
# Preset
# ---------------------------------------------------------------------------


@dataclass
class CastMatchPreset:
    """cast_match 프리셋.

    Attributes:
        a, b: Oklab a/b cast 값. v2부터는 `derive_bg_cast_for_match` 사용 권장
            (white anchor 기반, image-wide cast의 BG 색조 오염 회피).
        strength_shadow: shadow zone 적용 강도. 검증 후 default 확정 필요.
        strength_midtone: midtone zone 적용 강도. 검증 후 default 확정 필요.
        strength_highlight: highlight zone 적용 강도. 검증 후 default 확정 필요.

    Note:
        부스 철학: 환경광(ambient)이 shadow 영역에서 가장 큰 contribution,
        highlight는 키 라이트(direct) 지배 → strength_highlight=0이 합리.
        physical lighting이 90% 처리, cast_match는 10% 잔여 보정.
    """

    a: float = 0.0
    b: float = 0.0
    strength_shadow:    float = 0.75   # TODO: 검증 후 확정 (예상값)
    strength_midtone:   float = 0.25   # TODO: 검증 후 확정 (예상값)
    strength_highlight: float = 0.0    # TODO: 검증 후 확정 (예상값)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def apply_cast_match(
    fg_oklab: np.ndarray,
    preset: CastMatchPreset,
    alpha: np.ndarray | None = None,
) -> np.ndarray:
    """FG의 Oklab a/b 채널에 luminance zone-weighted uniform cast 적용.

    v2 (260501): 알고리즘 변경 없음. preset.a/b는 derive_bg_cast_for_match()
    helper로 결정 권장 (white anchor 기반).

    Args:
        fg_oklab: shape (H, W, 3), Oklab.
        preset: CastMatchPreset.
        alpha: shape (H, W), float [0,1]. None이면 모두 1.0으로 처리.

    Returns:
        새 배열 (비파괴), shape/dtype 보존. a/b만 변경, L 보존.
    """
    if preset.a == 0.0 and preset.b == 0.0:
        return fg_oklab.copy()

    L = fg_oklab[..., 0]
    shadow_w, midtone_w, highlight_w = luminance_zone_weights(L)

    lum_strength = (
        shadow_w * preset.strength_shadow
        + midtone_w * preset.strength_midtone
        + highlight_w * preset.strength_highlight
    )

    if alpha is None:
        alpha_gate = np.ones_like(L)
    else:
        alpha_gate = alpha

    # alpha 직접 곱 — alpha=0이면 eff=0 (매팅 잔여 그레이 영역 자연 처리,
    # 별도 threshold 불필요). 인섭 인계 문서 §2 결정.
    eff = lum_strength * alpha_gate

    result = fg_oklab.copy()
    result[..., 1] = result[..., 1] + (preset.a * eff).astype(fg_oklab.dtype)
    result[..., 2] = result[..., 2] + (preset.b * eff).astype(fg_oklab.dtype)
    return result
