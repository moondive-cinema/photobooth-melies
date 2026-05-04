"""validation/test_degrain.py — Phase 7 Step 2.

§6.1.2의 6+ 테스트.
"""

from __future__ import annotations

import numpy as np
import pytest

from compositing_proto.core.degrain import (
    DegrainPreset,
    GrainPlate,
    extract_bg,
    extract_fg,
)


def _make_image(h: int = 32, w: int = 32) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.random((h, w, 3), dtype=np.float32)


def _make_alpha(h: int = 32, w: int = 32) -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.random((h, w), dtype=np.float32)


def test_extract_bg_identity():
    """Default preset → clean_bg = bg (byte-identical), residual = zeros."""
    bg = _make_image()
    preset = DegrainPreset()
    clean, plate = extract_bg(bg, preset)
    np.testing.assert_array_equal(clean, bg)
    np.testing.assert_array_equal(plate.residual, np.zeros_like(bg))


def test_extract_fg_identity():
    """Default preset → clean_fg = fg (byte-identical), residual = zeros."""
    fg = _make_image()
    alpha = _make_alpha()
    preset = DegrainPreset()
    clean, plate = extract_fg(fg, alpha, preset)
    np.testing.assert_array_equal(clean, fg)
    np.testing.assert_array_equal(plate.residual, np.zeros_like(fg))


def test_grain_plate_source_bg():
    """extract_bg 결과 plate.source == 'bg_extracted'."""
    bg = _make_image()
    _, plate = extract_bg(bg, DegrainPreset())
    assert plate.source == "bg_extracted"
    assert isinstance(plate, GrainPlate)


def test_grain_plate_source_fg():
    """extract_fg 결과 plate.source == 'fg_extracted'."""
    fg = _make_image()
    alpha = _make_alpha()
    _, plate = extract_fg(fg, alpha, DegrainPreset())
    assert plate.source == "fg_extracted"


def test_grain_plate_residual_shape():
    """residual.shape == bg.shape."""
    bg = _make_image(64, 48)
    _, plate = extract_bg(bg, DegrainPreset())
    assert plate.residual.shape == bg.shape


def test_enabled_raises_bg():
    """enabled=True + method != 'none' → NotImplementedError (BG)."""
    bg = _make_image()
    preset = DegrainPreset(enabled=True, method="bilateral", bg_strength=0.5)
    with pytest.raises(NotImplementedError):
        extract_bg(bg, preset)


def test_enabled_raises_fg():
    """enabled=True + method != 'none' → NotImplementedError (FG)."""
    fg = _make_image()
    alpha = _make_alpha()
    preset = DegrainPreset(enabled=True, method="wavelet", fg_strength=0.5)
    with pytest.raises(NotImplementedError):
        extract_fg(fg, alpha, preset)


def test_metadata_placeholder_flag():
    """placeholder 경로에서 metadata['placeholder']=True."""
    bg = _make_image()
    _, plate = extract_bg(bg, DegrainPreset())
    assert plate.metadata.get("placeholder") is True
