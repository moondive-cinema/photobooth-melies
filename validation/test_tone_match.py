"""Sanity tests for tone_match.

합성 Oklab 배열로 단일 mid shift tone matching + Gaussian key dampening 동작 검증.
"""

import numpy as np

from compositing_proto.core.color_analysis import BgColorAnalysis, FgColorAnalysis
from compositing_proto.core.tone_match import (
    KEY_FALLOFF_SIGMA,
    KEY_TARGET,
    ToneMatchPreset,
    apply_tone_match,
)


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


# default mid=KEY_TARGET 으로 두어 dampening 영향이 없는 테스트 작성을 단순화.
# Dampening 자체는 별도 신규 테스트에서 검증.
def _fg(black=0.0, shadow=0.3, mid=0.6, highlight=0.85, white=1.0) -> FgColorAnalysis:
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


def _make_oklab_at_L(L_value: float, shape: tuple[int, int] = (16, 16)) -> np.ndarray:
    """단일 L 값으로 균일한 Oklab 배열."""
    arr = np.zeros((*shape, 3), dtype=np.float32)
    arr[..., 0] = L_value
    return arr


# ---------------------------------------------------------------------------
# Identity / signature 보존 테스트
# ---------------------------------------------------------------------------


def test_identity_strength_zero():
    """match_strength=0 → 출력 == 입력 (정확)."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    out = apply_tone_match(fg_oklab, _fg(), _bg(), ToneMatchPreset(match_strength=0.0))
    assert np.array_equal(out, fg_oklab)


def test_identity_same_anchors():
    """FG mid == BG mid → 출력 L ≈ 입력 L (tol < 1e-6)."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    out = apply_tone_match(fg_oklab, _fg(mid=0.5), _bg(mid=0.5), ToneMatchPreset(match_strength=1.0))
    assert np.max(np.abs(out[..., 0] - fg_oklab[..., 0])) < 1e-6


def test_a_b_channel_preserved():
    """출력 a, b 채널 == 입력 (bit-exact)."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0),
                           a=0.07, b=-0.05)
    out = apply_tone_match(fg_oklab, _fg(), _bg(), ToneMatchPreset(match_strength=1.0))
    assert np.array_equal(out[..., 1], fg_oklab[..., 1])
    assert np.array_equal(out[..., 2], fg_oklab[..., 2])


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


# ---------------------------------------------------------------------------
# Mid shift 동작 테스트 — 모두 fg.L_mid=KEY_TARGET (weight=1.0) 조건에서 검증.
# ---------------------------------------------------------------------------


def test_proportional_shift():
    """fg.L_mid=KEY_TARGET, BG mid 0.9, strength 1.0 → 모든 픽셀 L에 +0.3."""
    L = np.linspace(0.0, 0.6, 16, dtype=np.float32)[None, :].repeat(16, axis=0)
    fg_oklab = _make_oklab(L)
    out = apply_tone_match(
        fg_oklab,
        _fg(mid=0.6),
        _bg(mid=0.9),
        ToneMatchPreset(match_strength=1.0),
    )
    expected = L + 0.3
    assert np.max(np.abs(out[..., 0] - expected)) < 1e-5


def test_strength_interpolation():
    """match_strength=0.5 → shift의 절반 적용 (key_weight=1.0)."""
    L = np.linspace(0.0, 0.6, 16, dtype=np.float32)[None, :].repeat(16, axis=0)
    fg_oklab = _make_oklab(L)
    fg_a, bg_a = _fg(mid=0.6), _bg(mid=0.8)  # raw shift = +0.2

    full = apply_tone_match(fg_oklab, fg_a, bg_a, ToneMatchPreset(match_strength=1.0))
    half = apply_tone_match(fg_oklab, fg_a, bg_a, ToneMatchPreset(match_strength=0.5))

    expected_L = 0.5 * fg_oklab[..., 0] + 0.5 * full[..., 0]
    assert np.max(np.abs(half[..., 0] - expected_L)) < 1e-5


def test_high_key_bg_lifts_fg():
    """BG mid > FG mid (둘 다 target 근처) → 출력 L mean > 입력 L mean."""
    L = np.linspace(0.1, 0.6, 64, dtype=np.float32)[None, :].repeat(16, axis=0)
    fg_oklab = _make_oklab(L)
    out = apply_tone_match(
        fg_oklab,
        _fg(mid=0.6),
        _bg(mid=0.8),  # high-key
        ToneMatchPreset(match_strength=1.0),
    )
    assert out[..., 0].mean() > L.mean()


def test_low_key_bg_lowers_fg():
    """BG mid < FG mid (둘 다 target 근처) → 출력 L mean < 입력 L mean."""
    L = np.linspace(0.4, 0.9, 64, dtype=np.float32)[None, :].repeat(16, axis=0)
    fg_oklab = _make_oklab(L)
    out = apply_tone_match(
        fg_oklab,
        _fg(mid=0.6),
        _bg(mid=0.4),  # low-key
        ToneMatchPreset(match_strength=1.0),
    )
    assert out[..., 0].mean() < L.mean()


def test_dynamic_range_preserved():
    """clip 미발생 시 출력 (p99 - p1) == 입력 (p99 - p1)."""
    L = np.linspace(0.2, 0.7, 256, dtype=np.float32)[None, :].repeat(16, axis=0)
    fg_oklab = _make_oklab(L)
    out = apply_tone_match(
        fg_oklab,
        _fg(mid=0.6),
        _bg(mid=0.65),  # tiny shift, no clipping
        ToneMatchPreset(match_strength=1.0),
    )
    in_range = np.percentile(L, 99) - np.percentile(L, 1)
    out_range = np.percentile(out[..., 0], 99) - np.percentile(out[..., 0], 1)
    assert abs(out_range - in_range) < 1e-5


def test_clip_at_extremes():
    """입력 L=0.95 + shift +0.2 → 출력 L=1.0 (clip)."""
    L = np.array([[0.95]], dtype=np.float32)
    fg_oklab = _make_oklab(L)
    out = apply_tone_match(
        fg_oklab,
        _fg(mid=0.6),
        _bg(mid=0.8),  # raw shift = +0.2 → 0.95 + 0.2 = 1.15 → clip to 1.0
        ToneMatchPreset(match_strength=1.0),
    )
    assert abs(out[0, 0, 0] - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Gaussian key dampening 테스트
# ---------------------------------------------------------------------------


def test_dampening_at_target():
    """fg.L_mid == KEY_TARGET → key_weight=1.0, full mid_shift 적용."""
    L_in = 0.5
    fg_oklab = _make_oklab_at_L(L_in)
    out = apply_tone_match(
        fg_oklab,
        _fg(mid=KEY_TARGET),
        _bg(mid=KEY_TARGET + 0.1),  # raw shift +0.1
        ToneMatchPreset(match_strength=1.0),
    )
    assert abs(out[0, 0, 0] - (L_in + 0.1)) < 1e-5


def test_dampening_at_one_sigma():
    """fg.L_mid가 KEY_TARGET ± σ → weight ≈ exp(-1) ≈ 0.367."""
    L_in = 0.5
    fg_oklab = _make_oklab_at_L(L_in)
    out = apply_tone_match(
        fg_oklab,
        _fg(mid=KEY_TARGET + KEY_FALLOFF_SIGMA),  # distance = σ
        _bg(mid=KEY_TARGET + KEY_FALLOFF_SIGMA + 0.1),  # raw shift +0.1
        ToneMatchPreset(match_strength=1.0),
    )
    expected_weight = float(np.exp(-1.0))
    expected_shift = 0.1 * expected_weight
    assert abs(out[0, 0, 0] - (L_in + expected_shift)) < 1e-4


def test_dampening_at_two_sigma():
    """fg.L_mid가 KEY_TARGET ± 2σ → weight ≈ exp(-4) ≈ 0.018, shift 거의 0."""
    L_in = 0.5
    fg_oklab = _make_oklab_at_L(L_in)
    out = apply_tone_match(
        fg_oklab,
        _fg(mid=KEY_TARGET + 2 * KEY_FALLOFF_SIGMA),  # distance = 2σ
        _bg(mid=KEY_TARGET + 2 * KEY_FALLOFF_SIGMA + 0.1),
        ToneMatchPreset(match_strength=1.0),
    )
    expected_weight = float(np.exp(-4.0))
    expected_shift = 0.1 * expected_weight
    assert abs(out[0, 0, 0] - (L_in + expected_shift)) < 1e-4


def test_dampening_smooth_falloff():
    """fg.L_mid 인접 두 값 → 출력 차이가 매끄럽게 변화 (이산점 X)."""
    L_in = 0.5
    fg_oklab = _make_oklab_at_L(L_in)
    out1 = apply_tone_match(
        fg_oklab,
        _fg(mid=0.65), _bg(mid=0.75),
        ToneMatchPreset(match_strength=1.0),
    )
    out2 = apply_tone_match(
        fg_oklab,
        _fg(mid=0.66), _bg(mid=0.76),
        ToneMatchPreset(match_strength=1.0),
    )
    # Gaussian이 연속이므로 두 출력 차이가 작아야 함.
    diff = abs(out1[0, 0, 0] - out2[0, 0, 0])
    assert diff < 0.01


def test_dampening_symmetric():
    """fg.L_mid가 target ± δ → 두 케이스 weight 동일."""
    L_in = 0.5
    fg_oklab = _make_oklab_at_L(L_in)
    delta = 0.10
    raw_shift = 0.1
    out_low = apply_tone_match(
        fg_oklab,
        _fg(mid=KEY_TARGET - delta),
        _bg(mid=KEY_TARGET - delta + raw_shift),
        ToneMatchPreset(match_strength=1.0),
    )
    out_high = apply_tone_match(
        fg_oklab,
        _fg(mid=KEY_TARGET + delta),
        _bg(mid=KEY_TARGET + delta + raw_shift),
        ToneMatchPreset(match_strength=1.0),
    )
    # raw shift, weight 모두 동일 → 출력 동일
    assert abs(out_low[0, 0, 0] - out_high[0, 0, 0]) < 1e-5
