"""validation/test_defocus.py — Phase 7 Step 2.

§6.1.3의 6+ 테스트.
"""

from __future__ import annotations

import numpy as np
import pytest

from compositing_proto.core.defocus import DefocusPreset, apply_bg, apply_fg


def _make_image(h: int = 32, w: int = 32) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.random((h, w, 3), dtype=np.float32)


def _make_alpha(h: int = 32, w: int = 32) -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.random((h, w), dtype=np.float32)


def test_apply_bg_identity():
    """Default preset → 입력 = 출력 (byte-identical)."""
    bg = _make_image()
    out = apply_bg(bg, DefocusPreset())
    assert out is bg or np.array_equal(out, bg)


def test_apply_fg_identity():
    """Default preset → 입력 = 출력."""
    fg = _make_image()
    alpha = _make_alpha()
    out = apply_fg(fg, alpha, DefocusPreset())
    assert out is fg or np.array_equal(out, fg)


def test_depth_map_passthrough_bg():
    """depth_map 받아도 placeholder는 무시 — 입력 = 출력."""
    bg = _make_image()
    depth = np.full((32, 32), 0.5, dtype=np.float32)
    out = apply_bg(bg, DefocusPreset(), depth_map=depth)
    np.testing.assert_array_equal(out, bg)


def test_depth_map_passthrough_fg():
    """FG defocusë depth_map 받아도 placeholder는 무시."""
    fg = _make_image()
    alpha = _make_alpha()
    depth = np.full((32, 32), 0.5, dtype=np.float32)
    out = apply_fg(fg, alpha, DefocusPreset(), depth_map=depth)
    np.testing.assert_array_equal(out, fg)


def test_enabled_bg_raises():
    """enabled=True + bg_method != 'none' → NotImplementedError."""
    bg = _make_image()
    preset = DefocusPreset(enabled=True, bg_method="gaussian", bg_strength=0.5)
    with pytest.raises(NotImplementedError):
        apply_bg(bg, preset)


def test_enabled_fg_raises():
    """enabled=True + fg_method != 'none' → NotImplementedError."""
    fg = _make_image()
    alpha = _make_alpha()
    preset = DefocusPreset(
        enabled=True, fg_method="depth_based", fg_strength=0.5
    )
    with pytest.raises(NotImplementedError):
        apply_fg(fg, alpha, preset)


def test_alpha_passthrough_fg():
    """FG defocusì alpha 인자가 placeholder에서 무시되어도 받기는 함."""
    fg = _make_image()
    alpha = _make_alpha()
    out = apply_fg(fg, alpha, DefocusPreset())
    np.testing.assert_array_equal(out, fg)


def test_enabled_but_method_none_skips():
    """enabled=True지만 method='none'이면 placeholder 경로 (raise 안 함)."""
    bg = _make_image()
    preset = DefocusPreset(enabled=True, bg_method="none", fg_method="none")
    out = apply_bg(bg, preset)
    np.testing.assert_array_equal(out, bg)
