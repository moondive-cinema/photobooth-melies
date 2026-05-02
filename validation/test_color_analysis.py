"""Sanity tests for color_analysis.

합성 이미지로 측정값 동작을 검증한다.
정확한 임계값은 v1.6 first iteration 기준 — 검증 후 조정.
"""

import numpy as np
import pytest

from compositing_proto.core import colorspace
from compositing_proto.core.color_analysis import (
    _DIRECT_MIN_WEIGHT,
    BgColorAnalysis,
    FgColorAnalysis,
    analyze_bg,
    analyze_fg,
)


# ---------------------------------------------------------------------------
# Synthetic BG helpers (Phase 1.5)
# ---------------------------------------------------------------------------


def _synth_uniform_cast_bg(
    a_target: float, b_target: float, size: int = 512
) -> np.ndarray:
    """균일 (a, b) cast의 mid-gray BG. Oklab → sRGB round-trip."""
    L = np.full((size, size), 0.5, dtype=np.float32)
    a = np.full((size, size), a_target, dtype=np.float32)
    b = np.full((size, size), b_target, dtype=np.float32)
    oklab = np.stack([L, a, b], axis=-1)
    return colorspace.oklab_to_srgb(oklab)


def _synth_split_toned_bg(
    shadow_rgb: tuple[float, float, float],
    midtone_rgb: tuple[float, float, float],
    highlight_rgb: tuple[float, float, float],
    size: int = 512,
) -> np.ndarray:
    """Luminance gradient에 zone별 다른 RGB 값을 적용한 split-toned BG.

    수직 gradient: 위(highlight) → 아래(shadow). 각 영역에 지정 색조.
    Zone 경계에 luminance_zone_weights smoothness 반영하도록 그라데이션 사용.
    """
    bg = np.zeros((size, size, 3), dtype=np.float32)
    third = size // 3

    # Top third: highlight
    bg[:third, :, 0] = highlight_rgb[0]
    bg[:third, :, 1] = highlight_rgb[1]
    bg[:third, :, 2] = highlight_rgb[2]

    # Middle third: midtone
    bg[third:2 * third, :, 0] = midtone_rgb[0]
    bg[third:2 * third, :, 1] = midtone_rgb[1]
    bg[third:2 * third, :, 2] = midtone_rgb[2]

    # Bottom third: shadow
    bg[2 * third:, :, 0] = shadow_rgb[0]
    bg[2 * third:, :, 1] = shadow_rgb[1]
    bg[2 * third:, :, 2] = shadow_rgb[2]

    return bg


def _synth_sunset_bg(size: int = 512) -> np.ndarray:
    """Mixed lighting BG: 하단 warm magenta + 상단 일부 흰 highlight (sun).

    Direct (bright_neutral) cue가 활성될 만큼 highlight 면적 확보 (5% 이상).
    Ambient는 warm/magenta 쪽으로 끌려야 함.
    """
    bg = np.zeros((size, size, 3), dtype=np.float32)

    # Lower 2/3: warm magenta scene
    lower_start = size // 3
    bg[lower_start:, :, 0] = 0.85   # R
    bg[lower_start:, :, 1] = 0.45   # G
    bg[lower_start:, :, 2] = 0.55   # B

    # Upper 1/3: cool sky
    bg[:lower_start, :, 0] = 0.55
    bg[:lower_start, :, 1] = 0.62
    bg[:lower_start, :, 2] = 0.75

    # Sun band — bright near-white area near top (>5% area)
    sun_h_start = 0
    sun_h_end = size // 12   # ~8% area
    sun_w_start = size // 4
    sun_w_end = 3 * size // 4
    bg[sun_h_start:sun_h_end, sun_w_start:sun_w_end, :] = 0.97

    return bg


# ---------------------------------------------------------------------------
# BG analysis — uniform / cast / gradient
# ---------------------------------------------------------------------------


def test_bg_uniform_neutral_zero_cast():
    """Uniform mid-gray BG → cast ≈ 0, confidence high."""
    bg = np.full((128, 128, 3), 0.5, dtype=np.float32)
    r = analyze_bg(bg)

    assert abs(r.cast_a) < 1e-3
    assert abs(r.cast_b) < 1e-3
    assert r.cast_confidence > 0.9


def test_bg_warm_uniform_yellow_cast():
    """Warm BG → b > 0 (yellow shift)."""
    bg = np.zeros((128, 128, 3), dtype=np.float32)
    bg[..., 0] = 0.65
    bg[..., 1] = 0.55
    bg[..., 2] = 0.35
    r = analyze_bg(bg)

    assert r.cast_b > 0.01, f"expected yellow cast, got b={r.cast_b}"


def test_bg_cool_uniform_blue_cast():
    """Cool BG → b < 0 (blue shift)."""
    bg = np.zeros((128, 128, 3), dtype=np.float32)
    bg[..., 0] = 0.35
    bg[..., 1] = 0.50
    bg[..., 2] = 0.65
    r = analyze_bg(bg)

    assert r.cast_b < -0.01, f"expected blue cast, got b={r.cast_b}"


def test_bg_dataclass_frozen():
    bg = np.full((10, 10, 3), 0.5, dtype=np.float32)
    r = analyze_bg(bg)
    with pytest.raises(Exception):
        r.cast_a = 1.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 5-point tone anchors — ordering, dynamic range
# ---------------------------------------------------------------------------


def test_bg_tone_anchors_monotonic():
    """Gradient BG → 5-point anchor 단조 증가."""
    bg = np.zeros((100, 100, 3), dtype=np.float32)
    grad = np.linspace(0.0, 1.0, 100, dtype=np.float32)[:, None]
    bg[..., 0] = bg[..., 1] = bg[..., 2] = grad
    r = analyze_bg(bg)

    assert r.L_black < r.L_shadow < r.L_mid < r.L_highlight < r.L_white
    assert 0.0 <= r.L_black and r.L_white <= 1.0


def test_bg_tone_anchors_capture_true_dynamic_range():
    """Gradient BG p0.1/p99 anchor가 진짜 양 끝 dynamic range 잡음.

    이전 p10/p90은 양 끝의 10%를 버려서 dynamic range 압축됨 → 5-point는 p0.1/p99
    (Photoshop Auto Tone 표준). Oklab L은 perceptually uniform이라 sRGB 어두운
    영역이 더 펼쳐짐 (sRGB 0.001 ≈ Oklab L 0.04).
    """
    bg = np.zeros((1000, 1000, 3), dtype=np.float32)
    grad = np.linspace(0.0, 1.0, 1000, dtype=np.float32)[:, None]
    bg[..., 0] = bg[..., 1] = bg[..., 2] = grad
    r = analyze_bg(bg)

    # p0.1은 sRGB 양 끝 0.1% 영역 → Oklab L 매우 낮음 (perceptual 곡선)
    # p99는 sRGB 99% → Oklab L 0.99 (highlight는 비교적 선형)
    assert r.L_black < 0.12  # 거의 진짜 black 잡음
    assert r.L_white > 0.95  # 거의 진짜 white 잡음

    # 핵심: 이전 p10/p90 대비 양 끝 dynamic range가 더 넓어졌는지 검증
    # p10이었다면 L_black ≈ 0.30 정도, p0.1은 0.12 이하여야 의미 있음
    assert r.L_black < 0.20  # 이전 p10보다 명확히 어두움


def test_bg_tone_anchor_p20_p80_intermediate():
    """5-point에서 p20/p80은 양 끝과 mid 사이 중간 영역."""
    bg = np.zeros((1000, 1000, 3), dtype=np.float32)
    grad = np.linspace(0.0, 1.0, 1000, dtype=np.float32)[:, None]
    bg[..., 0] = bg[..., 1] = bg[..., 2] = grad
    r = analyze_bg(bg)

    # p20은 black과 mid 사이
    assert r.L_black < r.L_shadow < r.L_mid
    # p80은 mid와 white 사이
    assert r.L_mid < r.L_highlight < r.L_white


# ---------------------------------------------------------------------------
# WB cast: cue interaction
# ---------------------------------------------------------------------------


def test_bg_cue_disagreement_lowers_confidence():
    """전체 warm vs 큰 cool highlight → 낮은 confidence."""
    bg = np.zeros((100, 100, 3), dtype=np.float32)
    bg[..., 0] = 0.40
    bg[..., 1] = 0.30
    bg[..., 2] = 0.20
    bg[:30, :30, 0] = 0.65
    bg[:30, :30, 1] = 0.80
    bg[:30, :30, 2] = 1.00

    r = analyze_bg(bg)
    assert r.cast_confidence < 0.6


def test_bg_neutral_bright_falls_back_to_gray_world():
    """Bright이 무채면 bn_weight=0, gray-world 지배."""
    bg = np.zeros((100, 100, 3), dtype=np.float32)
    bg[..., 0] = 0.55
    bg[..., 1] = 0.45
    bg[..., 2] = 0.35
    bg[:5, :22, :] = 0.95

    r = analyze_bg(bg)
    assert r.cast_b > 0


# ---------------------------------------------------------------------------
# Dominant cue (Cheng 2015 #3, #4) — 단색 BG / variance
# ---------------------------------------------------------------------------


def test_bg_red_wall_dominant_catches_cast():
    """단색 빨간 벽 BG → dominant cue가 빨강 cast 잡음."""
    bg = np.zeros((128, 128, 3), dtype=np.float32)
    bg[..., 0] = 0.70
    bg[..., 1] = 0.20
    bg[..., 2] = 0.20
    r = analyze_bg(bg)

    assert r.cast_a > 0.05, f"expected strong red cast (a>0), got a={r.cast_a}"
    assert r.chroma_variance < 1e-4
    assert r.cast_confidence > 0.7


def test_bg_chroma_variance_low_for_uniform():
    """단일 색조 BG → variance ≈ 0."""
    bg = np.full((100, 100, 3), 0.5, dtype=np.float32)
    bg[..., 0] = 0.7
    r = analyze_bg(bg)
    assert r.chroma_variance < 1e-4


def test_bg_chroma_variance_high_for_diverse():
    """다양한 색조 BG → variance 큼."""
    rng = np.random.default_rng(42)
    bg = rng.random((128, 128, 3), dtype=np.float32)
    r = analyze_bg(bg)
    assert r.chroma_variance > 1e-3


def test_bg_gradient_low_variance_neutral_cast():
    """수직 gradient (회색조) → variance 낮음, 무채색 cast."""
    bg = np.zeros((100, 100, 3), dtype=np.float32)
    grad = np.linspace(0.1, 0.9, 100, dtype=np.float32)[:, None]
    bg[..., 0] = bg[..., 1] = bg[..., 2] = grad
    r = analyze_bg(bg)

    assert abs(r.cast_a) < 0.005
    assert abs(r.cast_b) < 0.005
    assert r.chroma_variance < 1e-4


# ---------------------------------------------------------------------------
# FG analysis — alpha filtering / fallback / ordering
# ---------------------------------------------------------------------------


def test_fg_alpha_filters_invalid_pixels():
    """alpha=0 영역은 측정 대상에서 제외."""
    fg = np.zeros((100, 100, 3), dtype=np.float32)
    fg[:50] = 0.8
    fg[50:] = 0.05

    alpha = np.zeros((100, 100), dtype=np.float32)
    alpha[:50] = 1.0

    r = analyze_fg(fg, alpha)
    assert r.L_black > 0.5
    assert r.L_white > 0.7


def test_fg_zero_alpha_returns_fallback():
    """모든 alpha=0 → identity 5-point fallback."""
    fg = np.full((10, 10, 3), 0.5, dtype=np.float32)
    alpha = np.zeros((10, 10), dtype=np.float32)
    r = analyze_fg(fg, alpha)
    assert r == FgColorAnalysis(
        L_black=0.0, L_shadow=0.25, L_mid=0.5, L_highlight=0.75, L_white=1.0
    )


def test_fg_5point_anchors_monotonic():
    rng = np.random.default_rng(42)
    fg = rng.random((100, 100, 3), dtype=np.float32)
    alpha = np.ones((100, 100), dtype=np.float32)
    r = analyze_fg(fg, alpha)
    assert r.L_black < r.L_shadow < r.L_mid < r.L_highlight < r.L_white


def test_fg_alpha_threshold_at_boundary():
    """alpha=0.5는 경계값 (>, not >=) → 포함 안 됨."""
    fg = np.full((10, 10, 3), 0.8, dtype=np.float32)
    alpha = np.full((10, 10), 0.5, dtype=np.float32)
    r = analyze_fg(fg, alpha)
    assert r == FgColorAnalysis(
        L_black=0.0, L_shadow=0.25, L_mid=0.5, L_highlight=0.75, L_white=1.0
    )


# ---------------------------------------------------------------------------
# Integration: BG-FG anchor pairing (tone_match에서 쓸 형태)
# ---------------------------------------------------------------------------


def test_bg_fg_5point_pairing_makes_sense():
    """tone_match가 받을 형태: 5쌍 (fg_anchor, bg_anchor)."""
    fg = np.full((100, 100, 3), 0.55, dtype=np.float32)
    alpha = np.ones((100, 100), dtype=np.float32)
    bg = np.full((100, 100, 3), 0.25, dtype=np.float32)

    fg_a = analyze_fg(fg, alpha)
    bg_a = analyze_bg(bg)

    pairs = [
        (fg_a.L_black, bg_a.L_black),
        (fg_a.L_shadow, bg_a.L_shadow),
        (fg_a.L_mid, bg_a.L_mid),
        (fg_a.L_highlight, bg_a.L_highlight),
        (fg_a.L_white, bg_a.L_white),
    ]
    # FG 단조, BG 단조
    assert all(pairs[i][0] <= pairs[i + 1][0] for i in range(4))
    assert all(pairs[i][1] <= pairs[i + 1][1] for i in range(4))
    # FG_mid > BG_mid (어두운 BG로 끌어내려야 함)
    assert pairs[2][0] > pairs[2][1]


# ---------------------------------------------------------------------------
# Cheng 2015 sanity — 4-cue 동작 종합 검증
# ---------------------------------------------------------------------------


def test_bg_4cue_strong_uniform_all_agree():
    """단색 강한 cast → 모든 cue 동일 방향 → 높은 confidence + 강한 cast."""
    bg = np.zeros((128, 128, 3), dtype=np.float32)
    bg[..., 0] = 0.20
    bg[..., 1] = 0.40
    bg[..., 2] = 0.80
    r = analyze_bg(bg)

    assert r.cast_b < -0.05
    assert r.cast_confidence > 0.8
    assert r.chroma_variance < 1e-4


# ---------------------------------------------------------------------------
# Phase 1.5 Commit 2: ambient/direct sub-cast (260430)
# ---------------------------------------------------------------------------


def test_ambient_direct_single_illuminant():
    """균일 D65 BG: ambient ≈ direct ≈ neutral cool. 두 sub-cast 가까움."""
    srgb = _synth_uniform_cast_bg(a_target=-0.006, b_target=-0.012, size=512)
    bg = analyze_bg(srgb)

    # Ambient는 cool 방향
    assert bg.ambient_cast_b < 0

    # Direct가 활성이면: 거리 작아야 함 (single illuminant)
    if not np.isnan(bg.direct_cast_b):
        d = ((bg.ambient_cast_a - bg.direct_cast_a) ** 2
             + (bg.ambient_cast_b - bg.direct_cast_b) ** 2) ** 0.5
        assert d < 0.02, f"Sub-casts diverge for single illuminant: dist={d:.4f}"


def test_ambient_direct_dual_illuminant_diverges():
    """Sunset BG: ambient (sky/scene avg) vs direct (sun/highlight) 갈라짐."""
    srgb = _synth_sunset_bg(size=512)
    bg = analyze_bg(srgb)

    # Direct 활성 (highlight 영역 있음)
    assert not np.isnan(bg.direct_cast_b), "Sunset should have active direct cast"

    # 두 sub-cast 거리 명확히 큼
    d = ((bg.ambient_cast_a - bg.direct_cast_a) ** 2
         + (bg.ambient_cast_b - bg.direct_cast_b) ** 2) ** 0.5
    assert d > 0.02, f"Sub-casts should diverge for sunset: dist={d:.4f}"


def test_direct_unavailable_when_bright_cue_dead():
    """Near-neutral BG: bright region에 cast 없음 → direct NaN.

    bn cue weight = chroma_of_bright / _BRIGHT_NEUTRAL_CHROMA_REF (0.05).
    매우 작은 cast (chroma < 0.005)이면 bn weight < _DIRECT_MIN_WEIGHT → NaN.
    (균일 colored BG는 bn cue 활성 — 균일하면 bright 영역도 같은 chroma 가짐.)
    """
    srgb = _synth_uniform_cast_bg(a_target=+0.002, b_target=+0.001, size=512)
    bg = analyze_bg(srgb)

    assert np.isnan(bg.direct_cast_a)
    assert np.isnan(bg.direct_cast_b)
    assert bg.direct_confidence < _DIRECT_MIN_WEIGHT

    # Ambient는 정상 (gw + dom 모두 활성)
    assert not np.isnan(bg.ambient_cast_a)
    assert bg.ambient_confidence > 0.3


def test_phase1_5_single_cast_unchanged():
    """Phase 1.5 추가가 기존 단일 cast 변경 없음 (회귀)."""
    srgb = _synth_uniform_cast_bg(a_target=-0.006, b_target=-0.012, size=512)
    bg = analyze_bg(srgb)

    assert abs(bg.cast_a - (-0.006)) < 0.005
    assert abs(bg.cast_b - (-0.012)) < 0.005


# ---------------------------------------------------------------------------
# Phase 1.5 Commit 3: RGB zone cast (260430)
# ---------------------------------------------------------------------------


def test_rgb_zone_grayscale_gradient_bg():
    """그레이스케일 gradient BG: 모든 zone에서 R≈G≈B (무채), 단조 luminance.

    균일 BG는 Oklab L이 1개 zone에만 떨어져 다른 zone empty (0,0,0).
    Gradient는 3 zone 모두 픽셀 채워져 zone semantic 자체를 검증.
    """
    grad = np.linspace(0.0, 1.0, 256, dtype=np.float32)[:, None]
    srgb = np.zeros((256, 256, 3), dtype=np.float32)
    srgb[..., 0] = srgb[..., 1] = srgb[..., 2] = grad
    bg = analyze_bg(srgb)

    zones = [
        ("shadow",    bg.shadow_r,    bg.shadow_g,    bg.shadow_b),
        ("midtone",   bg.midtone_r,   bg.midtone_g,   bg.midtone_b),
        ("highlight", bg.highlight_r, bg.highlight_g, bg.highlight_b),
    ]
    for name, r, g, b_val in zones:
        assert abs(r - g) < 0.01, f"{name} R-G mismatch: {r:.3f} vs {g:.3f}"
        assert abs(g - b_val) < 0.01, f"{name} G-B mismatch: {g:.3f} vs {b_val:.3f}"

    s_avg = (bg.shadow_r + bg.shadow_g + bg.shadow_b) / 3
    m_avg = (bg.midtone_r + bg.midtone_g + bg.midtone_b) / 3
    h_avg = (bg.highlight_r + bg.highlight_g + bg.highlight_b) / 3
    assert s_avg < m_avg < h_avg, f"Zone luminance not monotonic: {s_avg}/{m_avg}/{h_avg}"


def test_rgb_zone_split_toned_bg():
    """Split-toned BG: shadow=cool, highlight=warm. Zone에 반영."""
    srgb = _synth_split_toned_bg(
        shadow_rgb=(0.10, 0.12, 0.20),     # cool blue
        midtone_rgb=(0.50, 0.50, 0.50),    # neutral
        highlight_rgb=(0.90, 0.80, 0.60),  # warm orange
        size=512,
    )
    bg = analyze_bg(srgb)

    # Shadow는 B > R (cool)
    assert bg.shadow_b > bg.shadow_r
    # Highlight는 R > B (warm)
    assert bg.highlight_r > bg.highlight_b
    # Midtone은 거의 중성
    assert abs(bg.midtone_r - bg.midtone_b) < 0.05


def test_rgb_zone_does_not_break_oklab_pipeline():
    """RGB zone 추가가 Oklab 기반 cast/anchor 측정에 영향 없음 (회귀)."""
    rng = np.random.RandomState(42)
    srgb = rng.rand(256, 256, 3).astype(np.float32)
    bg = analyze_bg(srgb)

    # 기존 필드들이 정상 범위
    assert -0.4 < bg.cast_a < 0.4
    assert -0.4 < bg.cast_b < 0.4
    assert 0.0 <= bg.cast_confidence <= 1.0
    # 5-point monotonic
    assert (bg.L_black <= bg.L_shadow <= bg.L_mid
            <= bg.L_highlight <= bg.L_white)
    # 신규 RGB zone도 정상 범위
    assert 0.0 <= bg.shadow_r <= 1.0
    assert 0.0 <= bg.highlight_b <= 1.0
