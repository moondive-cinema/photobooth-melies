"""Sanity tests for anchor_match (Phase 2-A v4).

합성 Oklab 배열로 anchor-based exposure matching 동작 검증.
"""

import numpy as np

from compositing_proto.core.anchor_match import (
    GAMMA_MAX,
    GAMMA_MIN,
    AnchorMatchPreset,
    BgAnchors,
    FgAnchors,
    apply_anchor_match,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bg(black=0.10, mid=0.50, white=0.90, white_a=0.0, white_b=0.0,
        white_source="estimated", black_source="estimated") -> BgAnchors:
    return BgAnchors(
        L_white=white, L_black=black, L_mid=mid,
        white_a=white_a, white_b=white_b,
        white_source=white_source, black_source=black_source,
    )


def _fg(black=0.0, mid=0.5, white=1.0, source="percentile") -> FgAnchors:
    return FgAnchors(L_white=white, L_black=black, L_mid=mid, source=source)


def _make_oklab(L_values: np.ndarray, a: float = 0.05, b: float = -0.03) -> np.ndarray:
    """L 채널은 주어진 값, a/b는 균일하게 채워서 Oklab 배열 생성."""
    arr = np.zeros((*L_values.shape, 3), dtype=np.float32)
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
# 보존 테스트 (identity / 비파괴)
# ---------------------------------------------------------------------------


def test_identity_when_all_match_zero():
    """match_white=match_black=match_mid=0 → fg_oklab 변경 없음."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    out = apply_anchor_match(
        fg_oklab, _fg(), _bg(),
        AnchorMatchPreset(match_white=0.0, match_black=0.0, match_mid=0.0),
    )
    assert np.array_equal(out, fg_oklab)


def test_a_b_channels_preserved():
    """Oklab a, b 채널은 어떤 preset에서도 bit-exact 보존."""
    fg_oklab = _make_oklab(
        np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0),
        a=0.07, b=-0.05,
    )
    for preset in (
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=0.0),
        AnchorMatchPreset(match_white=0.5, match_black=0.5, match_mid=0.5),
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=1.0),
    ):
        out = apply_anchor_match(fg_oklab, _fg(), _bg(), preset)
        assert np.array_equal(out[..., 1], fg_oklab[..., 1])
        assert np.array_equal(out[..., 2], fg_oklab[..., 2])


def test_input_array_unchanged():
    """입력 fg_oklab 비파괴."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    snapshot = fg_oklab.copy()
    apply_anchor_match(
        fg_oklab, _fg(), _bg(),
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=1.0),
    )
    assert np.array_equal(fg_oklab, snapshot)


def test_returns_new_array():
    """반환은 새 array (id 다름)."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    out = apply_anchor_match(fg_oklab, _fg(), _bg(), AnchorMatchPreset())
    assert out is not fg_oklab


def test_dtype_preserved():
    """입력 dtype (float32) 보존."""
    fg_oklab = _make_oklab(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :].repeat(16, axis=0))
    out = apply_anchor_match(fg_oklab, _fg(), _bg(), AnchorMatchPreset())
    assert out.dtype == fg_oklab.dtype
    assert out.shape == fg_oklab.shape


def test_zero_fg_range_returns_identity():
    """fg.L_white == fg.L_black: 0 division 회피, identity."""
    fg_oklab = _make_oklab_at_L(0.5)
    out = apply_anchor_match(
        fg_oklab,
        _fg(black=0.5, mid=0.5, white=0.5),  # degenerate
        _bg(),
        AnchorMatchPreset(),
    )
    assert np.array_equal(out, fg_oklab)


# ---------------------------------------------------------------------------
# 알고리즘 정확성 테스트
# ---------------------------------------------------------------------------


def test_full_match_anchors_to_targets():
    """match_white=1, match_black=1: FG의 L_white/L_black 픽셀이 BG의 L_white/L_black로."""
    fg_a = _fg(black=0.10, mid=0.50, white=0.90)
    bg_a = _bg(black=0.20, mid=0.55, white=0.80)
    # 픽셀 두 개: FG anchor 위치
    L = np.array([[0.10, 0.90]], dtype=np.float32)
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=0.0),
    )
    # 0.10 → 0.20, 0.90 → 0.80
    assert abs(out[0, 0, 0] - 0.20) < 1e-5
    assert abs(out[0, 1, 0] - 0.80) < 1e-5


def test_partial_match_blends():
    """match_white=0.5: target_white = midpoint(fg_white, bg_white)."""
    fg_a = _fg(black=0.0, mid=0.5, white=1.0)
    bg_a = _bg(black=0.0, mid=0.5, white=0.6)  # bg_white = 0.6
    L = np.array([[1.0]], dtype=np.float32)  # fg_white 위치
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=0.5, match_black=0.0, match_mid=0.0),
    )
    # target_white = 0.5*1.0 + 0.5*0.6 = 0.8 → 픽셀 1.0이 0.8로 매핑
    assert abs(out[0, 0, 0] - 0.8) < 1e-5


def test_zero_match_keeps_fg_anchor_side():
    """match_white=0, match_black=1: white 측 FG 보존, black 측만 BG로 끌림."""
    fg_a = _fg(black=0.10, mid=0.50, white=0.90)
    bg_a = _bg(black=0.30, mid=0.55, white=0.80)
    L = np.array([[0.10, 0.90]], dtype=np.float32)
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=0.0, match_black=1.0, match_mid=0.0),
    )
    # target_white=0.90 (FG 보존), target_black=0.30 (BG로)
    assert abs(out[0, 0, 0] - 0.30) < 1e-5
    assert abs(out[0, 1, 0] - 0.90) < 1e-5


def test_linear_extrapolate_preserves_below_anchor():
    """L < fg.L_black 픽셀: 매칭 후에도 target_black 아래에 비례 위치.

    예: 픽셀 L=0.04, FG (b=0.10, w=0.78), BG (b=0.20, w=0.90), match=1.0
    L_norm = (0.04 - 0.10) / 0.68 = -0.088
    L_out = 0.20 + (-0.088) * 0.70 ≈ 0.139 (target_black 0.20 아래)
    """
    fg_a = _fg(black=0.10, mid=0.44, white=0.78)
    bg_a = _bg(black=0.20, mid=0.55, white=0.90)
    L = np.array([[0.04]], dtype=np.float32)
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=0.0),
    )
    expected = 0.20 + ((0.04 - 0.10) / 0.68) * (0.90 - 0.20)
    assert abs(out[0, 0, 0] - expected) < 1e-5
    assert out[0, 0, 0] < 0.20  # target_black 아래


def test_linear_extrapolate_preserves_above_anchor():
    """L > fg.L_white 픽셀: 매칭 후에도 target_white 위에 비례 위치 (clip 전 기준)."""
    fg_a = _fg(black=0.10, mid=0.44, white=0.78)
    bg_a = _bg(black=0.20, mid=0.55, white=0.85)
    L = np.array([[0.86]], dtype=np.float32)  # fg_white 0.78 위
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=0.0),
    )
    expected = 0.20 + ((0.86 - 0.10) / 0.68) * (0.85 - 0.20)
    assert abs(out[0, 0, 0] - expected) < 1e-5
    assert out[0, 0, 0] > 0.85  # target_white 위


def test_gamma_off_is_linear():
    """match_mid=0: anchor 사이가 정확한 직선."""
    fg_a = _fg(black=0.0, mid=0.5, white=1.0)
    bg_a = _bg(black=0.2, mid=0.7, white=0.8)
    # FG mid (0.5) 픽셀
    L = np.array([[0.5]], dtype=np.float32)
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=0.0),
    )
    # 직선: 0.5 → 0.2 + 0.5 * 0.6 = 0.5 (BG mid 0.7 무시)
    assert abs(out[0, 0, 0] - 0.5) < 1e-5


def test_gamma_full_matches_mid():
    """match_mid=1: bg.L_mid에 정확히 매칭.

    예: FG (b=0.0, m=0.5, w=1.0), BG (b=0.0, m=0.7, w=1.0)
    fg_mid_norm = 0.5, bg_mid_norm = 0.7
    gamma_target = log(0.7)/log(0.5) ≈ 0.515
    Apply: power(0.5, 0.515) ≈ 0.700 ← bg.L_mid 정확 매칭.
    """
    fg_a = _fg(black=0.0, mid=0.5, white=1.0)
    bg_a = _bg(black=0.0, mid=0.7, white=1.0)
    L = np.array([[0.5]], dtype=np.float32)  # FG mid
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=1.0),
    )
    assert abs(out[0, 0, 0] - 0.7) < 1e-4


def test_gamma_partial_blend():
    """match_mid=0.5: 직선 결과와 full gamma 결과의 중간."""
    fg_a = _fg(black=0.0, mid=0.5, white=1.0)
    bg_a = _bg(black=0.0, mid=0.7, white=1.0)
    L = np.array([[0.5]], dtype=np.float32)
    fg_oklab = _make_oklab(L)

    out_linear = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=0.0),
    )
    out_full = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=1.0),
    )
    out_half = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=0.5),
    )
    # gamma_applied = 1 + (gamma_target - 1) * 0.5 → 단조 보간
    # 출력은 linear와 full 사이
    lo = min(out_linear[0, 0, 0], out_full[0, 0, 0])
    hi = max(out_linear[0, 0, 0], out_full[0, 0, 0])
    assert lo - 1e-5 <= out_half[0, 0, 0] <= hi + 1e-5
    # 중간이어야 (linear/full 양 끝과 유의미하게 차이)
    assert abs(out_half[0, 0, 0] - out_linear[0, 0, 0]) > 1e-3
    assert abs(out_half[0, 0, 0] - out_full[0, 0, 0]) > 1e-3


def test_gamma_convention_asc_cdl():
    """ASC CDL Power 컨벤션 검증.

    Case 1: FG mid=0.7, BG mid=0.5 → fg_m^γ = bg_m → γ = log(0.5)/log(0.7) ≈ 1.94 > 1 (darken)
    Case 2: FG mid=0.3, BG mid=0.5 → γ = log(0.5)/log(0.3) ≈ 0.58 < 1 (lift)
    """
    fg_oklab = _make_oklab(np.array([[0.7]], dtype=np.float32))
    # Case 1: darken
    out_darken = apply_anchor_match(
        fg_oklab,
        _fg(black=0.0, mid=0.7, white=1.0),
        _bg(black=0.0, mid=0.5, white=1.0),
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=1.0),
    )
    # power(0.7, log(0.5)/log(0.7)) = 0.5
    assert abs(out_darken[0, 0, 0] - 0.5) < 1e-4

    # Case 2: lift
    fg_oklab2 = _make_oklab(np.array([[0.3]], dtype=np.float32))
    out_lift = apply_anchor_match(
        fg_oklab2,
        _fg(black=0.0, mid=0.3, white=1.0),
        _bg(black=0.0, mid=0.5, white=1.0),
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=1.0),
    )
    # power(0.3, log(0.5)/log(0.3)) = 0.5
    assert abs(out_lift[0, 0, 0] - 0.5) < 1e-4


# ---------------------------------------------------------------------------
# 안정성 테스트
# ---------------------------------------------------------------------------


def test_extreme_match_no_overflow():
    """match=1.0, BG anchor 0/1 극단: clip만 발생, NaN 없음."""
    L = np.linspace(0.0, 1.0, 256, dtype=np.float32)[None, :].repeat(16, axis=0)
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab,
        _fg(black=0.1, mid=0.5, white=0.9),
        _bg(black=0.0, mid=0.5, white=1.0),
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=1.0),
    )
    assert not np.isnan(out).any()
    assert not np.isinf(out).any()


def test_clip_to_unit_range():
    """결과 L은 항상 [0, 1] 범위."""
    L = np.linspace(-0.1, 1.1, 256, dtype=np.float32)[None, :].repeat(16, axis=0)
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab,
        _fg(black=0.10, mid=0.50, white=0.90),
        _bg(black=0.20, mid=0.55, white=0.85),
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=0.5),
    )
    assert (out[..., 0] >= 0.0).all()
    assert (out[..., 0] <= 1.0).all()


def test_gamma_with_mid_at_anchor_edge():
    """fg_mid_norm → 0 또는 1: clip(EPS, 1-EPS) 받음, NaN 없음.

    GAMMA_MIN/MAX 클립으로 결과 안정.
    """
    # fg.L_mid가 fg.L_black에 거의 맞닿음 → fg_mid_norm ≈ 0
    fg_a = _fg(black=0.10, mid=0.10001, white=0.90)
    bg_a = _bg(black=0.0, mid=0.5, white=1.0)
    L = np.linspace(0.10, 0.90, 32, dtype=np.float32)[None, :]
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=1.0),
    )
    assert not np.isnan(out).any()
    # gamma_target은 GAMMA_MIN/MAX 안 (간접 검증: 결과가 [0,1]에서 monotonic-ish)
    assert (out[..., 0] >= 0.0).all() and (out[..., 0] <= 1.0).all()


# ---------------------------------------------------------------------------
# Photographic key 의도 보존 (key dampening 폐기 검증)
# ---------------------------------------------------------------------------


def test_high_key_fg_preserves_relative_position():
    """High-key FG (mid_norm ~0.85): match_mid=0이면 매칭 후에도 mid_norm 0.85 보존.

    FG (b=0.10, m=0.78, w=0.90) → mid_norm = (0.78-0.10)/0.80 = 0.85
    BG (b=0.20, m=0.55, w=0.85), match_white=match_black=1.0, match_mid=0
    직접 매칭: FG mid=0.78 → 0.20 + 0.85 * 0.65 = 0.7525
    출력 mid_norm = (0.7525 - 0.20) / 0.65 = 0.85 ✓ (BG mid=0.55 무시 → photographic intent 보존)
    """
    fg_a = _fg(black=0.10, mid=0.78, white=0.90)
    bg_a = _bg(black=0.20, mid=0.55, white=0.85)
    L = np.array([[0.78]], dtype=np.float32)  # FG mid
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=0.0),
    )
    expected = 0.20 + 0.85 * 0.65  # = 0.7525
    assert abs(out[0, 0, 0] - expected) < 1e-5


def test_low_key_fg_preserves_relative_position():
    """Low-key FG (mid_norm ~0.15): 대칭 케이스."""
    # FG (b=0.10, m=0.22, w=0.90) → mid_norm = (0.22-0.10)/0.80 = 0.15
    fg_a = _fg(black=0.10, mid=0.22, white=0.90)
    bg_a = _bg(black=0.20, mid=0.65, white=0.85)
    L = np.array([[0.22]], dtype=np.float32)
    fg_oklab = _make_oklab(L)
    out = apply_anchor_match(
        fg_oklab, fg_a, bg_a,
        AnchorMatchPreset(match_white=1.0, match_black=1.0, match_mid=0.0),
    )
    expected = 0.20 + 0.15 * 0.65  # = 0.2975 (BG mid=0.65 무시)
    assert abs(out[0, 0, 0] - expected) < 1e-5
