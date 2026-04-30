"""Sanity tests for color_analysis.

합성 이미지로 측정값 동작을 검증한다.
정확한 임계값은 v1.6 first iteration 기준 — 검증 후 조정.
"""

import numpy as np
import pytest

from compositing_proto.core.color_analysis import (
    BgColorAnalysis,
    FgColorAnalysis,
    analyze_bg,
    analyze_fg,
)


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
    """Gradient BG p1/p99 anchor가 진짜 양 끝 dynamic range 잡음.

    이전 p10/p90은 양 끝의 10%를 버려서 dynamic range 압축됨 → 5-point는 p1/p99.
    Oklab L은 perceptually uniform이라 sRGB 어두운 영역이 더 펼쳐짐
    (sRGB 0.01 ≈ Oklab L 0.09).
    """
    bg = np.zeros((1000, 1000, 3), dtype=np.float32)
    grad = np.linspace(0.0, 1.0, 1000, dtype=np.float32)[:, None]
    bg[..., 0] = bg[..., 1] = bg[..., 2] = grad
    r = analyze_bg(bg)

    # p1은 sRGB 양 끝 1% 영역 → Oklab L 약 0.10 정도 (perceptual 곡선)
    # p99는 sRGB 99% → Oklab L 0.99 (highlight는 비교적 선형)
    assert r.L_black < 0.12  # 거의 진짜 black 잡음
    assert r.L_white > 0.95  # 거의 진짜 white 잡음

    # 핵심: 이전 p10/p90 대비 양 끝 dynamic range가 더 넓어졌는지 검증
    # p10이었다면 L_black ≈ 0.30 정도, p1은 0.12 이하여야 의미 있음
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
