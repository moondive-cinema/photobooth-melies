"""fallback_estimators.py — BG diffuse anchor 추정 (라벨 없을 시).

BG의 diffuse white / black anchor를 cast-relative chromaticity gating으로
추정. 절대 chromaticity 임계 (`C < 0.03`) 같은 D65 가정 estimator는
골든아워, 노을, 차스한 인테리어 등 환경 cast 강한 BG에서 실패하므로
BG 전체의 dominant cast 기준으로 *상대* chromaticity를 측정.

참고: 컴퓨터비전 컬러 사이언스의 "illuminant-relative chromaticity" /
"chromaticity-line analysis" (Cheng 2015, Finlayson) 표준 기법.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

# White estimator
ACHROMATIC_C_THRESHOLD = 0.03
"""cast-relative chroma 임계.
BG cast 보정 후 "거의 무채색"의 경계. ΔE ≈ 10 해당 — 인지 가능 색차의 경계.
"""

MIN_CAST_CONFIDENCE = 0.3
"""cast_confidence가 이 미만이면 multi-illuminant chaos로 간주.
cast-relative gating 신뢰 X → 2차 fallback (bounded percentile)으로.
"""

# White estimator 전용
CLIP_CEILING = 0.99
"""LMS 채널 ceiling 도달 → chroma 정보 무효 (white estimator 전용)."""

MIN_ACHROMATIC_COUNT_RATIO = 0.005
"""0.5% 이상 후보 있어야 1차 사용. 통계 noise 회피."""

PERCENTILE_MARGIN = 2.0
"""White 2차 fallback에서 클립 가장자리 anti-aliasing fringe 회피용.
Black은 sRGB에서 0 floor void가 흔치 않아 margin 적용을 폐지 (v2 §2)."""

FALLBACK_PERCENTILE_FLOOR = 90.0
"""white 2차 percentile 하한. clip 비율 매우 낮을 때 percentile이 97~99까지
올라가면 noise 민감 → 90 floor가 안정성 확보."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def estimate_bg_diffuse_white(
    L: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    bg_cast_a: float,
    bg_cast_b: float,
    cast_confidence: float,
) -> tuple[float, float, float]:
    """라벨 없는 BG에서 디퓨즈 화이트 추정.

    Cast-relative chromaticity gating: BG 전체 cast 기준으로 "환경 광에
    의해 균일하게 시프트된 디퓨즈 표면"을 찾음. 골든아워/노을/차스한 등
    환경 cast 강한 BG에서도 작동.

    1차 (cast-relative gating)가 실패하면 2차 fallback (clip-aware bounded
    percentile)으로 자동 전환.

    Args:
        L, a, b: BG Oklab 채널 (각각 H×W).
        bg_cast_a, bg_cast_b: `BgColorAnalysis.cast_a/b` (BG 전체 cast).
        cast_confidence: `BgColorAnalysis.cast_confidence` (0~1).

    Returns:
        (L_white, a_at_white, b_at_white). a/b는 cast 보정 *전* 절대값
        (cast_match v2가 환경 cast로 사용).
    """
    # Cast-relative chromaticity
    rel_a = a - bg_cast_a
    rel_b = b - bg_cast_b
    C_rel = np.sqrt(rel_a ** 2 + rel_b ** 2)

    # 1차: cast-relative achromatic + clip 회피
    achromatic = (C_rel < ACHROMATIC_C_THRESHOLD) & (L < CLIP_CEILING)

    use_cast_relative = (
        achromatic.sum() > MIN_ACHROMATIC_COUNT_RATIO * L.size
        and cast_confidence > MIN_CAST_CONFIDENCE
    )

    if use_cast_relative:
        L_white = float(np.percentile(L[achromatic], 95))
        # a, b: 후보 영역 평균 (cast 포함된 절대값 → cast_match가 사용)
        a_at = float(np.mean(a[achromatic]))
        b_at = float(np.mean(b[achromatic]))
        return L_white, a_at, b_at

    # 2차 fallback: clip-aware bounded percentile
    clip_ratio = float((L > CLIP_CEILING).mean())
    pct = max(99.0 - clip_ratio * 100.0 - PERCENTILE_MARGIN, FALLBACK_PERCENTILE_FLOOR)
    L_white = float(np.percentile(L, pct))

    pct_lo = max(pct - 2.0, 0.5)
    pct_hi = min(pct + 2.0, 99.5)
    near_white = (L >= np.percentile(L, pct_lo)) & (L <= np.percentile(L, pct_hi))
    if near_white.any():
        a_at = float(np.mean(a[near_white]))
        b_at = float(np.mean(b[near_white]))
    else:
        a_at, b_at = 0.0, 0.0

    return L_white, a_at, b_at


def estimate_bg_black(
    L: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[float, float, float]:
    """BG에서 black anchor 추정. 0.1 percentile 직접 사용.

    이름에 "diffuse" 없는 이유: black은 specular/diffuse 구분이 의미 없음
    (specular는 본질적으로 밝은 영역). white만 specular와 구별하기 위해
    "diffuse" 접두 사용.

    Percentile 0.1 (Photoshop Auto Tone 표준): "면적 있는 가장 어두운 영역".
    color_analysis._TONE_PERCENTILES와 동일 정의 — BG/FG/anchor 추정 모두
    같은 black 기준. 4K BG (8M 픽셀)에서 8000 픽셀 표본이라 통계 안정.

    margin 없는 이유 (cast_match v2 §2): black에서는 white의 specular/clip
    회피 같은 정당화가 약함. 0 floor void는 sRGB에서 흔치 않고, 흔치 않은
    영역을 위해 모든 BG에 over-lift 적용은 잘못된 trade. v4 fallback 첫 검증
    결과 모든 BG에서 black이 +0.03~+0.12 lift된 회귀 데이터 기반.

    Args:
        L, a, b: BG Oklab 채널 (각각 H×W).

    Returns:
        (L_black, a_at_black, b_at_black). a/b는 진단용.
    """
    pct = 0.1
    L_black = float(np.percentile(L, pct))

    # near_black 영역 (a/b 측정용): anchor 위쪽 좁은 window.
    # anchor가 0.1 percentile이지만 a/b 평균은 0.5~3 percentile에서 안정적
    # (단일 표본은 noisy). anchor와 사용 영역 분리는 의도된 설계.
    pct_lo = 0.5
    pct_hi = 3.0
    near_black = (L >= np.percentile(L, pct_lo)) & (L <= np.percentile(L, pct_hi))
    if near_black.any():
        a_at = float(np.mean(a[near_black]))
        b_at = float(np.mean(b[near_black]))
    else:
        a_at, b_at = 0.0, 0.0

    return L_black, a_at, b_at
