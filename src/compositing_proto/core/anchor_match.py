"""anchor_match.py — Anchor-based exposure matching (Phase 2-A v4).

FG의 Oklab L 채널을 BG anchor (white/black, optional mid)에 정합. Anchor는
diffuse 범위 — specular/clip은 제외. Linear extrapolate로 anchor 밖 디테일
보존, optional gamma로 mid match 추가 가능.

설계 원칙
---------
- Pure function. 호출자가 캐싱 자유.
- 비파괴: 입력 배열 변경 안 함, 새 배열 반환.
- L만 변경. a, b 채널은 bit-exact 보존 (hue 보존).
- Anchor 매칭 = dynamic range 매칭의 안전한 대안. 깨끗한 anchor + partial
  match strength로 사용.
- Linear extrapolate: anchor는 diffuse 범위만 정의. 머리/specular 등
  anchor 밖 픽셀은 anchor 사이 매핑의 *연속*으로 디테일 보존.

설계 결정
---------
- v3 Gaussian key dampening 폐기 — 직접 매칭이 photographic key 의도 보존.
- mid는 optional gamma (default off). ASC CDL Power 컨벤션:
  γ=1 identity, γ>1 darken, γ<1 lift.
- 극단 케이스 보호 최소화 (정상 사진에서 발생 안 하는 가드는 제거).
"""

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

# 0 division 방어 (정상 입력에서 발생 거의 없음, NaN 차단용)
EPS = 1e-6

# Gamma 클립. ASC CDL Power 컨벤션: 1.0=identity, >1=midtone darken, <1=lift.
# [0.5, 2.0]은 mid를 ~2x lift / ~2x darken 가능. 그 이상은 의미 없는 극단 곡선.
GAMMA_MIN = 0.5
GAMMA_MAX = 2.0


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BgAnchors:
    """BG의 노출 anchor (라벨 또는 fallback estimator).

    L_white, L_black은 *diffuse* 범위 anchor — specular/clip은 제외된 값.
    L_mid는 percentile-based (라벨 시 활용 가능, 본 모듈은 mid만 사용).

    Attributes:
        L_white: 디퓨즈 화이트 (Oklab L). 환경 광에 정상 노출된 디퓨즈 표면.
            라벨 우선, fallback 시 cast-relative chromaticity gating + bounded percentile.
        L_black: 디퓨즈 블랙 (Oklab L). 빛 안 닿는 깊은 그림자 (디테일 보존).
            라벨 우선, fallback 시 bounded percentile.
        L_mid: 노출 중심 (Oklab L). 항상 percentile-based (50th).
        white_a: 라벨 또는 추정된 white 위치의 a (cast_match v2 사용).
        white_b: white 위치의 b.
        white_source: "labeled" | "estimated" | "degenerate_fallback".
        black_source: "labeled" | "estimated" | "degenerate_fallback".
    """

    L_white: float
    L_black: float
    L_mid: float
    white_a: float
    white_b: float
    white_source: str
    black_source: str


@dataclass(frozen=True)
class FgAnchors:
    """FG의 노출 anchor.

    Phase 2-A v4에서는 percentile 기반 (현재 FgColorAnalysis 그대로 활용).
    향후 (별도 spec): 눈동자 sclera (L_white) + 콧구멍 (L_black) 자동 추출.

    Attributes:
        L_white: matting region의 99th percentile (현재 FgColorAnalysis.L_white).
        L_black: matting region의 1st percentile (현재 FgColorAnalysis.L_black).
        L_mid:   matting region의 50th percentile.
        source:  "percentile" | "labeled" | "facial_landmark" (향후 확장용).
    """

    L_white: float
    L_black: float
    L_mid: float
    source: str = "percentile"


@dataclass
class AnchorMatchPreset:
    """Anchor matching 프리셋.

    Default 0.65 / 0.85 / 0.0 = partial anchor 매칭, mid는 직선.
    Phase 2-A v4 검증에서 양 극단 (dining_room, backyard) ~50% 완화 효과 확인 →
    false case 회피를 위해 partial blend가 1.0 완전 매칭보다 안전.

    Attributes:
        match_white: white anchor 매칭 강도. 0=FG 보존, 1=BG에 완전 매칭.
        match_black: black anchor 매칭 강도. 동일.
        match_mid: mid (gamma) 매칭 강도. 0=직선 (default, photographic key 의도 보존),
            1=BG mid에 정확히 매칭. 검증 후 default 재고려 가능.
    """

    match_white: float = 0.65
    match_black: float = 0.85
    match_mid: float = 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def apply_anchor_match(
    fg_oklab: np.ndarray,
    fg_anchors: FgAnchors,
    bg_anchors: BgAnchors,
    preset: AnchorMatchPreset,
) -> np.ndarray:
    """FG의 Oklab L을 BG anchor에 정합.

    5단계: target blend → normalize → optional gamma → stretch + extrapolate → clip.
    a/b 채널은 bit-exact 보존.

    Args:
        fg_oklab: shape (H, W, 3), Oklab.
        fg_anchors: FG anchors.
        bg_anchors: BG anchors.
        preset: AnchorMatchPreset.

    Returns:
        새 배열 (비파괴), shape/dtype 보존. L만 변경, a/b 보존.
    """
    # Skip path
    if (
        preset.match_white <= 0.0
        and preset.match_black <= 0.0
        and preset.match_mid <= 0.0
    ):
        return fg_oklab.copy()

    # Step 1: target anchor (partial blend)
    tw = (1.0 - preset.match_white) * fg_anchors.L_white + preset.match_white * bg_anchors.L_white
    tb = (1.0 - preset.match_black) * fg_anchors.L_black + preset.match_black * bg_anchors.L_black

    # Step 2: normalize FG L
    fg_range = fg_anchors.L_white - fg_anchors.L_black
    if fg_range < EPS:
        return fg_oklab.copy()  # degenerate FG, 0 division 방어

    L = fg_oklab[..., 0]
    L_norm = (L - fg_anchors.L_black) / fg_range

    # Step 3: optional gamma (mid match)
    if preset.match_mid > 0.0:
        target_range = tw - tb
        fg_mid_norm = (fg_anchors.L_mid - fg_anchors.L_black) / fg_range
        bg_mid_norm = (bg_anchors.L_mid - tb) / max(target_range, EPS)

        # log(0) = -inf 방어. 정상 인물 사진은 mid_norm 0.3~0.86 (Phase 2 §4.3),
        # clip 받는 케이스는 드물지만 NaN 방지.
        fg_m = float(np.clip(fg_mid_norm, EPS, 1.0 - EPS))
        bg_m = float(np.clip(bg_mid_norm, EPS, 1.0 - EPS))

        # ASC CDL Power: fg_m^γ = bg_m → γ = log(bg_m) / log(fg_m).
        # 검증: fg=0.5, bg=0.7 → γ=log(0.7)/log(0.5)=0.515 → power(0.5, 0.515)=0.700 ✓
        gamma_target = float(np.clip(
            np.log(bg_m) / np.log(fg_m),
            GAMMA_MIN, GAMMA_MAX,
        ))
        gamma_applied = 1.0 + (gamma_target - 1.0) * preset.match_mid

        # gamma는 [0, 1] 안에서만 적용, 밖은 직선 extrapolate (linear 유지).
        # 거듭제곱 함수가 음수 input에서 정의 안 되는 문제도 자동 회피.
        L_curved = L_norm.copy()
        if abs(gamma_applied - 1.0) > 1e-4:
            in_range = (L_norm >= 0.0) & (L_norm <= 1.0)
            L_curved[in_range] = np.power(
                np.clip(L_norm[in_range], EPS, 1.0),
                gamma_applied,
            )
    else:
        L_curved = L_norm

    # Step 4: stretch + linear extrapolate (밖 영역도 그대로 비례 적용)
    L_out = tb + L_curved * (tw - tb)

    # Step 5: clip + return
    L_out = np.clip(L_out, 0.0, 1.0)
    result = fg_oklab.copy()
    result[..., 0] = L_out.astype(fg_oklab.dtype)
    return result
