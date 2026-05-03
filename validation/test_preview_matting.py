"""preview_matting v1.0 정적 검증.

8색 BG 팔레트 정의/값/범위.
"""

from tools.preview_matting import BG_COLORS


def test_bg_colors_palette_complete():
    """8색 팔레트가 명세대로 정의됨."""
    expected_keys = {
        "black", "gray", "white", "blue", "green",
        "magenta", "orange", "brown",
    }
    assert set(BG_COLORS.keys()) == expected_keys


def test_bg_colors_values_match_spec():
    """BG 컬러 RGB 값이 명세와 일치."""
    assert BG_COLORS["black"]   == (0.00, 0.00, 0.00)
    assert BG_COLORS["gray"]    == (0.50, 0.50, 0.50)
    assert BG_COLORS["white"]   == (1.00, 1.00, 1.00)
    assert BG_COLORS["blue"]    == (0.50, 0.50, 1.00)
    assert BG_COLORS["green"]   == (0.50, 1.00, 0.50)
    assert BG_COLORS["magenta"] == (1.00, 0.50, 1.00)
    assert BG_COLORS["orange"]  == (1.00, 0.75, 0.50)
    assert BG_COLORS["brown"]   == (0.40, 0.30, 0.20)


def test_bg_colors_in_unit_range():
    """모든 컬러 값이 [0, 1] 범위."""
    for name, rgb in BG_COLORS.items():
        assert all(0.0 <= c <= 1.0 for c in rgb), f"{name} out of range: {rgb}"
