"""Sanity tests for tone_match.

합성 Oklab 배열로 PCHIP tone matching 동작 검증.
"""

import numpy as np

from compositing_proto.core.color_analysis import BgColorAnalysis, FgColorAnalysis
from compositing_proto.core.tone_match import ToneMatchPreset, apply_tone_match


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bg(black=0.1, shadow=0.3, mid=0.5, highlight=0.7, white=0.9) -> BgColorAnalysis:
    return BgColorAnalysis(
        cast_a=0.0, cast_b=0.0, cast_confidence=1.0,
        L_black=black, L_shadow=shadow, L_mid=mid, L_highlight=highlight, L_white=white,
        chroma_variance=0.0,
        ambient_cast_a=0.0, ambient_cast_b=0.0, ambient_confidence=1.0,
        direct_cast_a=float("nan"), direct_cast_b=float("nan"), direct_confidence=0.0,
        shadow_r=0.0, shadow_g=0.0, shadow_b=0.0,
        midtone_r=0.5, midtone_g=0.5, midtone_b=0.5,
        highlight_r=1.0, highlight_g=1.0, highlight_b=1.0,
    )


def _fg(black=0.0, shadow=0.25, mid=0.5, highlight=0.75, white=1.0) -> FgColorAnalysis:
    return FgColorAnalysis(
        L_black=black, L_shadow=shadow, L_mid=mid, L_highlight=highlight, L_white=white,
    )


def _make_oklab(L_values: np.ndarray, a: float = 0.05, b: float = -0.03) -> np.ndarray:
    """L 채널은 주어진 값, a/b는 채워서 Oklab 배열 생성."""
    H, W = L_values.shape
    arr = np.zeros((H, W, 3), dtype=np.float32)
    arr[..., 0] = L_values
    arr[..., 1] = a
    arr[..., 2] = b
    return arr


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_identity_strength_zero():
    """match_strength=0 → 출력 == 입력 (정확)."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    out = apply_tone_match(fg_oklab, _fg(), _bg(), ToneMatchPreset(match_strength=0.0))
    assert np.array_equal(out, fg_oklab)


def test_identity_same_anchors():
    """FG/BG anchor 동일 → 출력 L ≈ 입력 L (tol < 1e-6)."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    same = _bg(black=0.0, shadow=0.25, mid=0.5, highlight=0.75, white=1.0)
    out = apply_tone_match(fg_oklab, _fg(), same, ToneMatchPreset(match_strength=1.0))
    assert np.max(np.abs(out[..., 0] - fg_oklab[..., 0])) < 1e-6


def test_proportional_mapping():
    """선형 anchor → 양 끝과 중간 매핑 정확."""
    L = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    fg_oklab = _make_oklab(L)
    out = apply_tone_match(
        fg_oklab,
        _fg(black=0.0, shadow=0.25, mid=0.5, highlight=0.75, white=1.0),
        _bg(black=0.1, shadow=0.3, mid=0.5, highlight=0.7, white=0.9),
        ToneMatchPreset(match_strength=1.0),
    )
    out_L = out[0, :, 0]
    assert abs(out_L[0] - 0.1) < 1e-5
    assert abs(out_L[1] - 0.5) < 1e-5
    assert abs(out_L[2] - 0.9) < 1e-5


def test_strength_interpolation():
    """match_strength=0.5 → 출력은 (입력, 완전 매핑) 사이 선형 보간."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    fg_a, bg_a = _fg(), _bg(black=0.1, shadow=0.3, mid=0.5, highlight=0.7, white=0.9)

    full = apply_tone_match(fg_oklab, fg_a, bg_a, ToneMatchPreset(match_strength=1.0))
    half = apply_tone_match(fg_oklab, fg_a, bg_a, ToneMatchPreset(match_strength=0.5))

    expected_L = 0.5 * fg_oklab[..., 0] + 0.5 * full[..., 0]
    expected_L = np.clip(expected_L, 0.0, 1.0)
    assert np.max(np.abs(half[..., 0] - expected_L)) < 1e-5


def test_monotonic_output():
    """단조 증가 입력 → 단조 비감소 출력."""
    L = np.linspace(0.0, 1.0, 256, dtype=np.float32)[None, :]
    fg_oklab = _make_oklab(L)
    out = apply_tone_match(
        fg_oklab,
        _fg(black=0.0, shadow=0.2, mid=0.4, highlight=0.6, white=1.0),
        _bg(black=0.05, shadow=0.4, mid=0.6, highlight=0.8, white=0.95),
        ToneMatchPreset(match_strength=1.0),
    )
    out_L = out[0, :, 0]
    diffs = np.diff(out_L)
    assert (diffs >= -1e-6).all(), f"Non-monotonic output, min diff {diffs.min()}"


def test_a_b_channel_preserved():
    """출력 a, b 채널 == 입력 (bit-exact)."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0),
                           a=0.07, b=-0.05)
    out = apply_tone_match(fg_oklab, _fg(), _bg(), ToneMatchPreset(match_strength=1.0))
    assert np.array_equal(out[..., 1], fg_oklab[..., 1])
    assert np.array_equal(out[..., 2], fg_oklab[..., 2])


def test_degenerate_anchors():
    """FG anchor 모두 동일 → epsilon 처리로 PCHIP 에러 안 남, 정상 동작."""
    fg_oklab = _make_oklab(np.full((4, 4), 0.5, dtype=np.float32))
    fg_a = _fg(black=0.5, shadow=0.5, mid=0.5, highlight=0.5, white=0.5)
    out = apply_tone_match(fg_oklab, fg_a, _bg(), ToneMatchPreset(match_strength=1.0))

    assert not np.isnan(out).any()
    assert ((out[..., 0] >= 0.0) & (out[..., 0] <= 1.0)).all()


def test_extrapolation_clip():
    """입력 L에 -0.05, 1.05 outlier → 출력 [0, 1] 범위."""
    L = np.array([[-0.05, 0.5, 1.05]], dtype=np.float32)
    fg_oklab = _make_oklab(L)
    out = apply_tone_match(
        fg_oklab,
        _fg(black=0.0, shadow=0.25, mid=0.5, highlight=0.75, white=1.0),
        _bg(black=0.1, shadow=0.3, mid=0.5, highlight=0.7, white=0.9),
        ToneMatchPreset(match_strength=1.0),
    )
    out_L = out[0, :, 0]
    assert (out_L >= 0.0).all() and (out_L <= 1.0).all()


def test_returns_new_array():
    """비파괴: 입력 fg_oklab 변경 안 됨."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    snapshot = fg_oklab.copy()
    out = apply_tone_match(fg_oklab, _fg(), _bg(), ToneMatchPreset(match_strength=1.0))

    assert out is not fg_oklab
    assert np.array_equal(fg_oklab, snapshot), "Input array was mutated"


def test_dtype_shape_preserved():
    """입력 dtype/shape == 출력 dtype/shape."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    out = apply_tone_match(fg_oklab, _fg(), _bg(), ToneMatchPreset(match_strength=1.0))
    assert out.shape == fg_oklab.shape
    assert out.dtype == fg_oklab.dtype


def test_partial_flat_bg_anchors():
    """dst가 partial flat (p20 = p50)일 때 출력에 hard transition 없음.

    근거: PCHIP은 dst plateau를 derivative=0으로 자연 처리.
    Fix 1 (dst _enforce_strict_monotonic 제거)에 대한 회귀 테스트.
    """
    fg_a = _fg(black=0.0, shadow=0.25, mid=0.5, highlight=0.75, white=1.0)
    # BG: shadow == mid (midtone-heavy BG)
    bg_a = _bg(black=0.1, shadow=0.4, mid=0.4, highlight=0.7, white=0.95)

    # FG의 shadow→mid 연속 입력 (L: 0.25 → 0.5, 256 steps)
    L = np.linspace(0.25, 0.5, 256, dtype=np.float32)[None, :]
    fg_oklab = _make_oklab(L)

    out = apply_tone_match(fg_oklab, fg_a, bg_a, ToneMatchPreset(match_strength=1.0))
    out_L = out[0, :, 0]

    # dst를 _enforce_strict_monotonic 처리하면 [0.4, 0.4+eps] 구간에서 단일 step
    # diff > 0.1의 hard transition 발생. threshold 0.05는 정상 인접 diff(~3e-3)
    # 대비 ~16배 safety margin.
    diffs = np.abs(np.diff(out_L))
    assert diffs.max() < 0.05, (
        f"Hard transition detected: max diff {diffs.max():.4f}. "
        f"Likely dst plateau handling regressed."
    )
