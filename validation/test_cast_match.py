"""Sanity tests for cast_match.

합성 Oklab 배열로 zone-weighted cast + alpha gating 동작 검증.
"""

import numpy as np

from compositing_proto.core.cast_match import CastMatchPreset, apply_cast_match


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_oklab(L: np.ndarray, a: float = 0.0, b: float = 0.0) -> np.ndarray:
    """L 채널은 주어진 값, a/b는 균일하게 채운 Oklab 배열."""
    arr = np.zeros((*L.shape, 3), dtype=np.float32)
    arr[..., 0] = L
    arr[..., 1] = a
    arr[..., 2] = b
    return arr


def _midtone_L(shape=(16, 16)) -> np.ndarray:
    """L=0.5 (midtone zone 한가운데)."""
    return np.full(shape, 0.5, dtype=np.float32)


def _gradient_L(width: int = 256) -> np.ndarray:
    """수직 gradient L: 0 → 1 (shadow → highlight)."""
    return np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_identity_zero_cast():
    """a=0, b=0 → 출력 == 입력 (정확)."""
    fg_oklab = _make_oklab(_midtone_L(), a=0.04, b=-0.02)
    out = apply_cast_match(fg_oklab, CastMatchPreset(a=0.0, b=0.0))
    assert np.array_equal(out, fg_oklab)


def test_identity_zero_strength():
    """모든 strength=0 → eff=0 → a, b 변화 없음."""
    fg_oklab = _make_oklab(_midtone_L(), a=0.04, b=-0.02)
    preset = CastMatchPreset(
        a=0.05, b=-0.03,
        strength_shadow=0.0, strength_midtone=0.0, strength_highlight=0.0,
    )
    out = apply_cast_match(fg_oklab, preset)
    assert np.array_equal(out[..., 1], fg_oklab[..., 1])
    assert np.array_equal(out[..., 2], fg_oklab[..., 2])


def test_uniform_cast_no_alpha():
    """L=0.5 균일 패치, midtone-only strength=1 → a += 0.05, b -= 0.03."""
    fg_oklab = _make_oklab(_midtone_L(), a=0.0, b=0.0)
    preset = CastMatchPreset(
        a=0.05, b=-0.03,
        strength_shadow=0.0, strength_midtone=1.0, strength_highlight=0.0,
    )
    out = apply_cast_match(fg_oklab, preset)
    # L=0.5는 midtone weight ≈ 1.0 (shadow_edge=0.25, highlight_edge=0.75)
    assert np.allclose(out[..., 1], 0.05, atol=1e-5)
    assert np.allclose(out[..., 2], -0.03, atol=1e-5)


def test_zone_weighting_shadow_only():
    """L gradient + strength_shadow=1, 다른 zone=0 → shadow(L→0) 강, highlight(L→1) 미적용."""
    fg_oklab = _make_oklab(_gradient_L(256))
    preset = CastMatchPreset(
        a=0.05, b=0.0,
        strength_shadow=1.0, strength_midtone=0.0, strength_highlight=0.0,
    )
    out = apply_cast_match(fg_oklab, preset)
    a_out = out[0, :, 1]
    # shadow 영역 (L≈0): full 적용
    assert a_out[0] > 0.04
    # highlight 영역 (L≈1): 거의 0
    assert abs(a_out[-1]) < 0.005


def test_zone_weighting_highlight_only():
    """대칭: strength_highlight=1만, shadow 미적용."""
    fg_oklab = _make_oklab(_gradient_L(256))
    preset = CastMatchPreset(
        a=0.05, b=0.0,
        strength_shadow=0.0, strength_midtone=0.0, strength_highlight=1.0,
    )
    out = apply_cast_match(fg_oklab, preset)
    a_out = out[0, :, 1]
    # shadow 영역 (L≈0): 거의 0
    assert abs(a_out[0]) < 0.005
    # highlight 영역 (L≈1): full 적용
    assert a_out[-1] > 0.04


def test_alpha_gating_full():
    """alpha=1.0 → full strength 적용 (no-alpha와 동일)."""
    fg_oklab = _make_oklab(_midtone_L(), a=0.0, b=0.0)
    alpha = np.ones((16, 16), dtype=np.float32)
    preset = CastMatchPreset(a=0.05, b=-0.03, strength_midtone=1.0,
                             strength_shadow=0.0, strength_highlight=0.0)
    out = apply_cast_match(fg_oklab, preset, alpha=alpha)
    assert np.allclose(out[..., 1], 0.05, atol=1e-5)
    assert np.allclose(out[..., 2], -0.03, atol=1e-5)


def test_alpha_gating_zero():
    """alpha=0.0 → 변화 없음 (a, b bit-exact)."""
    fg_oklab = _make_oklab(_midtone_L(), a=0.04, b=-0.02)
    alpha = np.zeros((16, 16), dtype=np.float32)
    preset = CastMatchPreset(a=0.05, b=-0.03, strength_midtone=1.0,
                             strength_shadow=1.0, strength_highlight=1.0)
    out = apply_cast_match(fg_oklab, preset, alpha=alpha)
    assert np.array_equal(out[..., 1], fg_oklab[..., 1])
    assert np.array_equal(out[..., 2], fg_oklab[..., 2])


def test_alpha_gating_partial():
    """alpha=0.5 → strength의 절반 적용."""
    fg_oklab = _make_oklab(_midtone_L(), a=0.0, b=0.0)
    alpha = np.full((16, 16), 0.5, dtype=np.float32)
    preset = CastMatchPreset(a=0.10, b=0.0, strength_midtone=1.0,
                             strength_shadow=0.0, strength_highlight=0.0)
    out = apply_cast_match(fg_oklab, preset, alpha=alpha)
    assert np.allclose(out[..., 1], 0.05, atol=1e-5)


def test_alpha_none_equals_ones():
    """alpha=None → alpha=np.ones(...)와 출력 동일."""
    fg_oklab = _make_oklab(_gradient_L(256), a=0.02, b=-0.01)
    preset = CastMatchPreset(a=0.05, b=-0.03)

    out_none = apply_cast_match(fg_oklab, preset, alpha=None)
    out_ones = apply_cast_match(
        fg_oklab, preset, alpha=np.ones(fg_oklab.shape[:2], dtype=np.float32)
    )
    assert np.array_equal(out_none, out_ones)


def test_l_channel_preserved():
    """출력 L == 입력 L (bit-exact)."""
    fg_oklab = _make_oklab(_gradient_L(256), a=0.02, b=-0.01)
    preset = CastMatchPreset(a=0.05, b=-0.03)
    out = apply_cast_match(fg_oklab, preset)
    assert np.array_equal(out[..., 0], fg_oklab[..., 0])


def test_returns_new_array():
    """비파괴: 입력 fg_oklab 변경 안 됨."""
    fg_oklab = _make_oklab(_midtone_L(), a=0.02, b=-0.01)
    snapshot = fg_oklab.copy()
    out = apply_cast_match(fg_oklab, CastMatchPreset(a=0.05, b=-0.03))

    assert out is not fg_oklab
    assert np.array_equal(fg_oklab, snapshot), "Input array was mutated"


def test_dtype_shape_preserved():
    """입력 dtype/shape == 출력 dtype/shape."""
    fg_oklab = _make_oklab(_midtone_L(), a=0.02, b=-0.01)
    out = apply_cast_match(fg_oklab, CastMatchPreset(a=0.05, b=-0.03))
    assert out.shape == fg_oklab.shape
    assert out.dtype == fg_oklab.dtype
