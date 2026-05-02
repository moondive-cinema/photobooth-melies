"""Sanity tests for cast_resolver (Phase 2-A v2).

derive_bg_cast_for_match 동작 검증.
"""

from compositing_proto.core.anchor_match import BgAnchors
from compositing_proto.core.color_analysis import BgColorAnalysis
from compositing_proto.preset.cast_resolver import derive_bg_cast_for_match


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bg_anchors(
    white_a: float = 0.01,
    white_b: float = 0.04,
    white_source: str = "estimated",
) -> BgAnchors:
    return BgAnchors(
        L_white=0.85, L_black=0.15, L_mid=0.50,
        white_a=white_a, white_b=white_b,
        white_source=white_source, black_source="estimated",
    )


def _bg_an(cast_a: float = 0.05, cast_b: float = 0.10) -> BgColorAnalysis:
    return BgColorAnalysis(
        cast_a=cast_a, cast_b=cast_b, cast_confidence=0.9,
        L_black=0.05, L_shadow=0.25, L_mid=0.50, L_highlight=0.75, L_white=0.95,
        chroma_variance=0.001,
        ambient_cast_a=0.0, ambient_cast_b=0.0, ambient_confidence=0.9,
        direct_cast_a=float("nan"), direct_cast_b=float("nan"), direct_confidence=0.0,
        shadow_r=0.0, shadow_g=0.0, shadow_b=0.0,
        midtone_r=0.5, midtone_g=0.5, midtone_b=0.5,
        highlight_r=1.0, highlight_g=1.0, highlight_b=1.0,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_weight_label_zero_returns_image_wide():
    """weight_label=0: image-wide cast 그대로 반환 (v1과 동일 동작)."""
    a, b = derive_bg_cast_for_match(
        _bg_anchors(white_a=0.01, white_b=0.04),
        _bg_an(cast_a=0.05, cast_b=0.10),
        weight_label=0.0,
    )
    assert abs(a - 0.05) < 1e-6
    assert abs(b - 0.10) < 1e-6


def test_weight_label_one_returns_anchor_cast():
    """weight_label=1: white_a, white_b 그대로 반환."""
    a, b = derive_bg_cast_for_match(
        _bg_anchors(white_a=0.01, white_b=0.04),
        _bg_an(cast_a=0.05, cast_b=0.10),
        weight_label=1.0,
    )
    assert abs(a - 0.01) < 1e-6
    assert abs(b - 0.04) < 1e-6


def test_weight_label_half_blends():
    """weight_label=0.5: 두 입력의 산술 평균."""
    a, b = derive_bg_cast_for_match(
        _bg_anchors(white_a=0.01, white_b=0.04),
        _bg_an(cast_a=0.05, cast_b=0.10),
        weight_label=0.5,
    )
    assert abs(a - 0.5 * (0.01 + 0.05)) < 1e-6  # = 0.03
    assert abs(b - 0.5 * (0.04 + 0.10)) < 1e-6  # = 0.07


def test_default_weight_label_is_0_7():
    """default weight_label=0.7."""
    a, b = derive_bg_cast_for_match(
        _bg_anchors(white_a=0.01, white_b=0.04),
        _bg_an(cast_a=0.05, cast_b=0.10),
    )
    assert abs(a - (0.7 * 0.01 + 0.3 * 0.05)) < 1e-6  # = 0.022
    assert abs(b - (0.7 * 0.04 + 0.3 * 0.10)) < 1e-6  # = 0.058


def test_degenerate_source_falls_back_to_image_wide():
    """white_source='degenerate_fallback': weight_label 무관, image-wide 강제.

    degenerate 시 white_a/b는 신뢰할 만한 측정이 아니므로 helper가 안전한
    image-wide path로 fallback.
    """
    a, b = derive_bg_cast_for_match(
        _bg_anchors(white_a=0.99, white_b=-0.99, white_source="degenerate_fallback"),
        _bg_an(cast_a=0.05, cast_b=0.10),
        weight_label=1.0,  # 무시되어야 함
    )
    assert abs(a - 0.05) < 1e-6
    assert abs(b - 0.10) < 1e-6


def test_returns_floats():
    """반환은 (float, float) 형태."""
    a, b = derive_bg_cast_for_match(_bg_anchors(), _bg_an())
    assert isinstance(a, float)
    assert isinstance(b, float)
