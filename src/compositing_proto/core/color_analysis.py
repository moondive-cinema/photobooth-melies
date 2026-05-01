"""Color measurement infrastructure for compositing v1.6.

BG/FG 측정값을 단일 source of truth로 제공한다.
Stage 1 (Match)의 자동 입력 — tone_match는 percentile, cast_match는 cast 사용.

설계 원칙
---------
- Pure function. 호출자가 캐싱 자유 (preset baking, in-memory cache, recompute).
- 측정과 적용 분리. 이 모듈은 적용에 관여하지 않는다.
- WB 추정은 4-cue (Cheng 2015 features 기반):
    1. Average chromaticity   (gray-world)
    2. Brightest chromaticity (bright-neutral)
    3. Dominant chromaticity  (Oklab a,b 평면 mode — Cheng의 dominant + mode 통합)
    + chroma_variance         (cue weight 결정 보조)
  추후 보강 후보: multimodal 검출, dark-neutral, memory-color (semantic 의존).
- Tone anchor는 5-point (p1/p20/p50/p80/p99):
    p1/p99 — 진짜 black/white (outlier 제외한 dynamic range)
    p20/p80 — shadow/highlight anchor (filmic toe/shoulder 영역,
              사진 18% gray 측광 표준 근처)
    p50 — mid anchor
  3-point 대비 콘트라스트 매칭 가능 (Resolve, Nuke, Photoshop curves 표준).

가정
----
- 입력 색공간: sRGB float [0,1]. (color management은 호출자 책임 — v1.6
  스코프 외, 추후 명시 정리)
- BG는 alpha 없이 dense.
- FG는 alpha와 짝.

알려진 한계
----------
- Bright-neutral은 percentile 기반 → 5% 미만 면적의 작은 highlight outlier
  (예: 작은 창문/구름점)는 cue로 못 잡음. 큰 BG (4K)에서는 픽셀 절대 수가
  많아 영향 적지만, 작은 highlight 의존 BG가 카탈로그에 흔하면 보강 필요
  (절대 임계 L>0.95 추가 또는 luminance cluster 검출).
- Dominant은 32×32 histogram bin → 작은 이미지(<512²)에서는 noisy.
"""

from dataclasses import dataclass

import numpy as np

from . import colorspace


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BgColorAnalysis:
    """배경 측정 결과.

    cast_match.preset.a/b의 자동 입력, tone_match의 target anchor.
    """

    # ─── Phase 1: 기존 필드 ──────────────────────────────────────────────────

    # Cast (Oklab a, b 단위. 시각적 의미: a=마젠타-그린, b=옐로우-블루)
    cast_a: float
    cast_b: float
    cast_confidence: float  # 0~1, 활성 cue 간 일치도

    # Tone anchor 5-point (Oklab L 단위)
    L_black: float      # p0.1 — 진짜 black (Photoshop Auto Tone 표준)
    L_shadow: float     # p20  — shadow anchor (filmic toe 영역)
    L_mid: float        # p50  — mid anchor
    L_highlight: float  # p80  — highlight anchor (filmic shoulder 영역)
    L_white: float      # p99  — 진짜 white (outlier 제외)

    # Chroma 분산 (Oklab a, b 분산의 합)
    # 단색 BG ≈ 0, 다양한 색조 BG는 큼.
    # dominant cue 신뢰도 + 단색 BG 검출 보조로 사용.
    chroma_variance: float

    # ─── Phase 1.5 신규 (260430): 측정만, Phase 2 미사용 ────────────────────

    # Sub-cast (Ultimatte ambient/direct insight, Phase 2 cast_match 미사용)
    # 4-cue 합치기 전 두 sub-cast를 분리 노출. 향후 split-toning 활용.
    ambient_cast_a: float       # gray_world + dominant 가중평균
    ambient_cast_b: float
    ambient_confidence: float   # (gw.w + dom.w) / 1.5, clamped 0~1

    direct_cast_a: float        # bright_neutral cue 직접값
    direct_cast_b: float        # bright cue weight < _DIRECT_MIN_WEIGHT 시 NaN
    direct_confidence: float    # bright cue weight 자체

    # RGB zone cast (sRGB 0~1, diagnostic — Nuke split-toning reference)
    # zone weight는 Oklab L 기반 (cast_match와 동일).
    shadow_r: float
    shadow_g: float
    shadow_b: float
    midtone_r: float
    midtone_g: float
    midtone_b: float
    highlight_r: float
    highlight_g: float
    highlight_b: float


@dataclass(frozen=True)
class FgColorAnalysis:
    """전경(인물) 측정 결과.

    tone_match의 source anchor. BG와 대칭 5-point.
    """

    L_black: float      # p0.1 — Photoshop Auto Tone 표준 (BG와 동일)
    L_shadow: float     # p20
    L_mid: float        # p50
    L_highlight: float  # p80
    L_white: float      # p99


# ---------------------------------------------------------------------------
# Internal constants
# v1.6 first iteration. 검증 후 조정.
# ---------------------------------------------------------------------------

# FG 분석 시 매팅 잔여 영역 제외. 0.5는 안전한 중간값 — 헤어 엣지 일부 포함되나
# 측정은 percentile 기반이라 outlier 영향 적음.
_FG_ALPHA_THRESHOLD = 0.5

# Tone anchor percentile (BG/FG 공통)
# p0.1: 진짜 black (Photoshop Auto Tone 산업 표준 — 면적 있는 가장 어두운
#       영역). p1보다 outlier에 더 민감하지만 4K에서는 8천 픽셀로 안정.
# p99: 진짜 white (BG는 estimate_bg_diffuse_white로 별도 추정, FG는 그대로 사용)
# p20/p80: shadow/highlight anchor — 18% gray 측광 표준 근처
#          (Photoshop quartile 25/75 대안, 양 끝 anchor와 거리 균등)
# p50: mid
_TONE_PERCENTILES = (0.1, 20, 50, 80, 99)

# Cue 1: Gray-world cue의 base weight. Bright/Dominant과 합산.
_GRAY_WORLD_WEIGHT = 0.5

# Cue 2: Bright neutral — 상위 N% 밝기를 "직접광/흰 표면 후보"로 간주
_BRIGHT_NEUTRAL_PCTL = 95.0
# Bright 영역 chroma가 이 값에 도달하면 "명확한 cast"로 간주 (full weight)
# Oklab chroma 0.05 ≈ 약한 tint 임계 (예: 일몰빛 0.04~0.06)
_BRIGHT_NEUTRAL_CHROMA_REF = 0.05

# Cue 3: Dominant chromaticity — Oklab (a, b) 2D histogram의 peak
# 32×32=1024 bins. 4K BG (8M 픽셀)에서 평균 8000/bin → 안정.
# 작은 이미지(<512²)에서는 noisy (한계 명시됨).
_DOMINANT_BINS = 32
# Oklab a, b 표준 범위. 일반 sRGB gamut 통과 후 ±0.3 내에 들어감.
_OKLAB_AB_HALFRANGE = 0.3
# Dominant bin이 전체의 이 비율 이상이면 full weight.
# 32×32=1024 bins에서 uniform 분포 = 0.001/bin.
# 0.05 ≈ "한 색조에 5% 이상 몰림" → 단색/저분산 BG 신호.
_DOMINANT_FRACTION_REF = 0.05

# Confidence: cue 간 (a, b) 거리 평균이 이 값 이상이면 confidence 0.
# 인지 가능 cast 차이 임계.
_CAST_AGREEMENT_REF = 0.03

# Direct cast 활성 임계 — bright_neutral cue weight가 이 값 이하면
# direct sub-cast unavailable (NaN). 0.1은 5% 면적 위 highlight의 약한 cast 정도.
# 너무 낮으면 noise 잡음, 너무 높으면 mid-bright BG에서 direct 못 잡음.
_DIRECT_MIN_WEIGHT = 0.1

# Ambient confidence 정규화 — gw fixed 0.5 + dom max 1.0 = max 1.5
_MAX_AMBIENT_WEIGHT = 1.5


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_bg(bg_srgb: np.ndarray) -> BgColorAnalysis:
    """배경 sRGB 이미지를 분석.

    Args:
        bg_srgb: H×W×3 sRGB float [0,1].

    Returns:
        BgColorAnalysis.
    """
    bg_oklab = colorspace.srgb_to_oklab(bg_srgb)
    L = bg_oklab[..., 0]
    a = bg_oklab[..., 1]
    b = bg_oklab[..., 2]

    pcts = np.percentile(L, _TONE_PERCENTILES)
    cast_a, cast_b, cast_conf, chroma_var, ambient, direct = _estimate_wb_cast(L, a, b)
    ambient_a, ambient_b, ambient_conf = ambient
    direct_a, direct_b, direct_conf = direct

    # Phase 1.5: RGB zone cast (split-toning diagnostic)
    shadow_rgb, midtone_rgb, highlight_rgb = _compute_rgb_zone_casts(bg_srgb, L)

    return BgColorAnalysis(
        cast_a=cast_a,
        cast_b=cast_b,
        cast_confidence=cast_conf,
        L_black=float(pcts[0]),
        L_shadow=float(pcts[1]),
        L_mid=float(pcts[2]),
        L_highlight=float(pcts[3]),
        L_white=float(pcts[4]),
        chroma_variance=chroma_var,
        # ambient/direct sub-cast
        ambient_cast_a=ambient_a,
        ambient_cast_b=ambient_b,
        ambient_confidence=ambient_conf,
        direct_cast_a=direct_a,
        direct_cast_b=direct_b,
        direct_confidence=direct_conf,
        # RGB zone cast
        shadow_r=shadow_rgb[0],
        shadow_g=shadow_rgb[1],
        shadow_b=shadow_rgb[2],
        midtone_r=midtone_rgb[0],
        midtone_g=midtone_rgb[1],
        midtone_b=midtone_rgb[2],
        highlight_r=highlight_rgb[0],
        highlight_g=highlight_rgb[1],
        highlight_b=highlight_rgb[2],
    )


def analyze_fg(fg_srgb: np.ndarray, alpha: np.ndarray) -> FgColorAnalysis:
    """전경(인물) sRGB 이미지를 분석.

    alpha > _FG_ALPHA_THRESHOLD인 픽셀만 측정 대상.

    Args:
        fg_srgb: H×W×3 sRGB float [0,1].
        alpha: H×W float [0,1] matte.

    Returns:
        FgColorAnalysis. FG 영역이 아예 없으면 identity fallback (NaN 회피).
    """
    valid = alpha > _FG_ALPHA_THRESHOLD
    if not valid.any():
        # 호출 자체가 잘못된 상황이지만 NaN 전파 방지 — identity 5-point
        return FgColorAnalysis(
            L_black=0.0, L_shadow=0.25, L_mid=0.5, L_highlight=0.75, L_white=1.0
        )

    fg_oklab = colorspace.srgb_to_oklab(fg_srgb)
    L_valid = fg_oklab[..., 0][valid]

    pcts = np.percentile(L_valid, _TONE_PERCENTILES)
    return FgColorAnalysis(
        L_black=float(pcts[0]),
        L_shadow=float(pcts[1]),
        L_mid=float(pcts[2]),
        L_highlight=float(pcts[3]),
        L_white=float(pcts[4]),
    )


# ---------------------------------------------------------------------------
# Internal: WB cast estimation (4-cue)
# ---------------------------------------------------------------------------


def _estimate_wb_cast(
    L: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[
    float,                        # cast_a
    float,                        # cast_b
    float,                        # confidence
    float,                        # chroma_variance
    tuple[float, float, float],   # ambient (a, b, confidence)
    tuple[float, float, float],   # direct (a, b, confidence)
]:
    """Multi-cue WB 추정 + Phase 1.5 ambient/direct sub-cast 분리.

    Cheng 2015 features 기반: average / brightest / dominant chromaticity.
    (Cheng의 dominant + mode는 Oklab a,b 평면 dominant 1개로 통합 — Oklab은
    이미 luminance와 분리되어 있어 두 개 따로 둘 이유 없음.)

    Phase 1.5 (260430): cue 산출 직후 ambient/direct sub-cast도 계산.
    측정만 — 단일 cast (cast_a, cast_b)는 기존대로 가중평균.

    Returns:
        (cast_a, cast_b, confidence, chroma_variance, ambient, direct).
    """
    # Cue 1: Gray-world
    gw = _cue_gray_world(a, b)

    # Cue 2: Bright-neutral
    bn = _cue_bright_neutral(L, a, b)

    # Cue 3: Dominant chromaticity (Oklab a,b 평면 mode)
    dom_a, dom_b, dom_w, chroma_var = _cue_dominant(a, b)
    dom = (dom_a, dom_b, dom_w)

    gw_a, gw_b, gw_w = gw
    bn_a, bn_b, bn_w = bn

    # 가중평균 결합 (단일 cast)
    total_w = gw_w + bn_w + dom_w
    cast_a = (gw_a * gw_w + bn_a * bn_w + dom_a * dom_w) / total_w
    cast_b = (gw_b * gw_w + bn_b * bn_w + dom_b * dom_w) / total_w

    # Confidence: 활성 cue 간 일치도
    confidence = _cue_agreement([gw, bn, dom])

    # Phase 1.5: ambient/direct 분리
    ambient, direct = _compute_sub_casts(gw, bn, dom)

    return float(cast_a), float(cast_b), confidence, chroma_var, ambient, direct


def _cue_gray_world(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Cue 1: 전체 평균. 항상 활성, fixed weight."""
    return float(np.mean(a)), float(np.mean(b)), _GRAY_WORLD_WEIGHT


def _cue_bright_neutral(
    L: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[float, float, float]:
    """Cue 2: 상위 N% 밝기 영역 평균. chroma 클수록 강한 cue.

    가정: 가장 밝은 영역은 직접광 또는 흰 표면 → cast 직접 반영.
    """
    L_thresh = float(np.percentile(L, _BRIGHT_NEUTRAL_PCTL))
    mask = L >= L_thresh
    if not mask.any():
        return 0.0, 0.0, 0.0

    bn_a = float(np.mean(a[mask]))
    bn_b = float(np.mean(b[mask]))
    chroma = (bn_a * bn_a + bn_b * bn_b) ** 0.5
    weight = min(1.0, chroma / _BRIGHT_NEUTRAL_CHROMA_REF)
    return bn_a, bn_b, weight


def _cue_dominant(
    a: np.ndarray, b: np.ndarray
) -> tuple[float, float, float, float]:
    """Cue 3: Oklab (a, b) 평면 2D histogram의 peak.

    Cheng 2015의 dominant chromaticity + mode of chromaticity palette를 통합.
    단색 BG (예: 빨간 벽)에서 매우 강력한 cue — gray-world의 알려진 한계 보완.

    Returns:
        (dom_a, dom_b, weight, chroma_variance).
    """
    flat_a = a.ravel()
    flat_b = b.ravel()

    H, a_edges, b_edges = np.histogram2d(
        flat_a,
        flat_b,
        bins=_DOMINANT_BINS,
        range=[
            (-_OKLAB_AB_HALFRANGE, _OKLAB_AB_HALFRANGE),
            (-_OKLAB_AB_HALFRANGE, _OKLAB_AB_HALFRANGE),
        ],
    )

    # Peak bin
    peak_idx_flat = int(np.argmax(H))
    peak_a_idx, peak_b_idx = np.unravel_index(peak_idx_flat, H.shape)

    # Peak bin 안의 실제 픽셀 평균 사용 (bin 중심값을 쓰면 quantization error
    # 발생 — 예: uniform (0,0) BG에서 0이 bin edge에 위치해 중심값 0.009가
    # dominant으로 잡힘). bin 안 평균은 quantization 오차 없음.
    peak_mask = (
        (flat_a >= a_edges[peak_a_idx])
        & (flat_a < a_edges[peak_a_idx + 1])
        & (flat_b >= b_edges[peak_b_idx])
        & (flat_b < b_edges[peak_b_idx + 1])
    )
    if peak_mask.any():
        dom_a = float(np.mean(flat_a[peak_mask]))
        dom_b = float(np.mean(flat_b[peak_mask]))
    else:
        # 안전 fallback (정상 호출에선 도달 안 함)
        dom_a = float((a_edges[peak_a_idx] + a_edges[peak_a_idx + 1]) * 0.5)
        dom_b = float((b_edges[peak_b_idx] + b_edges[peak_b_idx + 1]) * 0.5)

    # Peak fraction = 전체 픽셀 중 dominant bin 픽셀 비율
    total = flat_a.size
    peak_count = float(H[peak_a_idx, peak_b_idx])
    peak_fraction = peak_count / total

    # 비율이 클수록 강한 cue (단색 BG → fraction ≈ 1.0)
    weight = min(1.0, peak_fraction / _DOMINANT_FRACTION_REF)

    # chroma_variance: a, b 분산의 합 (단색 BG ≈ 0)
    chroma_variance = float(np.var(flat_a) + np.var(flat_b))

    return dom_a, dom_b, weight, chroma_variance


def _cue_agreement(cues: list[tuple[float, float, float]]) -> float:
    """활성화된 cue 간 (a, b) 평균 거리를 confidence로 변환.

    cues: [(a, b, weight), ...]. weight=0인 cue는 제외.
    """
    active = [(a, b) for a, b, w in cues if w > 0]

    if len(active) <= 1:
        # 활성 cue 1개 이하 — 일치도 측정 불가, 중간 confidence
        return 0.5

    # 모든 쌍의 거리 평균
    total_dist = 0.0
    pairs = 0
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            da = active[i][0] - active[j][0]
            db = active[i][1] - active[j][1]
            total_dist += (da * da + db * db) ** 0.5
            pairs += 1

    avg_dist = total_dist / pairs
    # 거리 0이면 confidence 1, _CAST_AGREEMENT_REF 이상이면 0
    confidence = max(0.0, 1.0 - avg_dist / _CAST_AGREEMENT_REF)
    return float(confidence)


def _compute_sub_casts(
    gw: tuple[float, float, float],
    bn: tuple[float, float, float],
    dom: tuple[float, float, float],
) -> tuple[
    tuple[float, float, float],  # ambient (a, b, confidence)
    tuple[float, float, float],  # direct (a, b, confidence)
]:
    """4-cue를 ambient (gw + dom)와 direct (bn) 두 sub-cast로 분리.

    Ultimatte 12 Ambient/Direct Light 분리 통찰의 사전 측정.

    물리적 의미:
    - 흰 표면 cast (bright_neutral) = 환경광 직접 측정
      (white card / color checker 워크플로우와 같은 원리)
    - 장면 평균 + 색상 peak (gray_world + dominant) = 확산 환경광 평균
    - 두 값이 다르면 mixed lighting (sunset의 sky vs sun)

    cast_match는 단일 cast (cast_a, cast_b) 사용 유지. 본 sub-cast는
    측정만, 향후 v1.7+ split-toning 또는 zone-별 cast 도입 시 활용.

    Args:
        gw: gray_world cue (a, b, weight). weight는 fixed _GRAY_WORLD_WEIGHT.
        bn: bright_neutral cue (a, b, weight). weight 0~1.
        dom: dominant cue (a, b, weight). weight 0~1.

    Returns:
        (ambient, direct), each as (a, b, confidence).
        direct는 bn weight 미달 시 (NaN, NaN, weight) 형태.
    """
    gw_a, gw_b, gw_w = gw
    bn_a, bn_b, bn_w = bn
    dom_a, dom_b, dom_w = dom

    # Ambient = gw + dom 가중평균
    ambient_w_sum = gw_w + dom_w
    if ambient_w_sum > 1e-6:
        ambient_a = (gw_a * gw_w + dom_a * dom_w) / ambient_w_sum
        ambient_b = (gw_b * gw_w + dom_b * dom_w) / ambient_w_sum
    else:
        ambient_a = ambient_b = 0.0
    ambient_conf = float(np.clip(ambient_w_sum / _MAX_AMBIENT_WEIGHT, 0.0, 1.0))

    # Direct = bn 직접값. weight 미달 시 NaN.
    if bn_w >= _DIRECT_MIN_WEIGHT:
        direct_a, direct_b = float(bn_a), float(bn_b)
    else:
        direct_a = direct_b = float("nan")
    direct_conf = float(bn_w)

    return (ambient_a, ambient_b, ambient_conf), (direct_a, direct_b, direct_conf)


def _compute_rgb_zone_casts(
    bg_srgb: np.ndarray,
    L: np.ndarray,
) -> tuple[
    tuple[float, float, float],  # shadow (r, g, b)
    tuple[float, float, float],  # midtone
    tuple[float, float, float],  # highlight
]:
    """L 채널 zone weight로 sRGB R/G/B 평균 측정.

    Zone 정의는 cast_match와 동일 (luminance_zone_weights 함수 재사용).
    합산 weight는 BG 전체에서 1.0이 안 될 수 있음 (zone 사이 경계는 soft).

    출력 9 개. Diagnostic 용도 — Nuke split-toning workflow에 직접 비교
    reference. 향후 v1.7+ split-toning cast 도입 시 직접 활용 가능.

    Note: BG는 전체 영역 측정 (alpha 무관). FG와 달리 매핑 잔여 문제 없음.

    Args:
        bg_srgb: H×W×3 sRGB float [0,1].
        L: H×W Oklab L 채널. analyze_bg에서 이미 계산됨, 재사용.

    Returns:
        (shadow_rgb, midtone_rgb, highlight_rgb), each (r, g, b) tuple.
    """
    shadow_w, midtone_w, highlight_w = colorspace.luminance_zone_weights(L)

    def _weighted_mean_rgb(weights: np.ndarray) -> tuple[float, float, float]:
        w_sum = float(weights.sum())
        if w_sum < 1e-6:
            return (0.0, 0.0, 0.0)
        r = float((bg_srgb[..., 0] * weights).sum() / w_sum)
        g = float((bg_srgb[..., 1] * weights).sum() / w_sum)
        b = float((bg_srgb[..., 2] * weights).sum() / w_sum)
        return (r, g, b)

    return (
        _weighted_mean_rgb(shadow_w),
        _weighted_mean_rgb(midtone_w),
        _weighted_mean_rgb(highlight_w),
    )
