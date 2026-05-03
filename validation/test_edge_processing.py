"""Sanity tests for edge_processing (Phase 3+4 v1.6).

restore_edge_color, compose_over, light_wrap, edge_blend 단위 검증.

회귀 테스트 (`test_restore_default_matches_v15_edge_extend`)는 v1.5
`_edge_extend`와 default preset 결과의 bit-exact 동등성을 확인.
"""

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

from compositing_proto.core.edge_processing import (
    EPS_ALPHA,
    SOLID_ALPHA_THRESHOLD,
    EdgeBlendPreset,
    EdgeColorRestorePreset,
    LightWrapPreset,
    compose_over,
    edge_blend,
    light_wrap,
    restore_edge_color,
)


# ---------------------------------------------------------------------------
# v1.5 회귀 비교용 모듈 로드 (_archive)
# ---------------------------------------------------------------------------


def _load_v15_module():
    """v1.5 edge_processing을 importlib로 직접 로드 (sys.path 오염 회피).

    `from __future__ import annotations` + dataclass 조합은 모듈이
    sys.modules에 등록되어야 ClassVar 검사에 성공하므로, 모듈을 명시 등록.
    """
    module_name = "edge_processing_v15"
    if module_name in sys.modules:
        return sys.modules[module_name]
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    v15_path = (
        repo_root
        / "_archive"
        / "compositing_proto_v1.5"
        / "core"
        / "edge_processing.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, v15_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_alpha_solid_with_band(
    shape: tuple[int, int] = (64, 64),
    band_value: float = 0.5,
) -> np.ndarray:
    """중앙에 alpha=1 solid 영역 (≥100 px), 외곽 띠에 band_value, 가장자리 0."""
    H, W = shape
    alpha = np.zeros((H, W), dtype=np.float32)
    # 중앙 solid (≥ MIN_SOLID_PIXELS)
    alpha[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4] = 1.0
    # 외곽 한 칸 띠 (alpha=band)
    alpha[H // 4 - 2 : H // 4, W // 4 : 3 * W // 4] = band_value
    alpha[3 * H // 4 : 3 * H // 4 + 2, W // 4 : 3 * W // 4] = band_value
    alpha[H // 4 : 3 * H // 4, W // 4 - 2 : W // 4] = band_value
    alpha[H // 4 : 3 * H // 4, 3 * W // 4 : 3 * W // 4 + 2] = band_value
    return alpha


def _make_fg_lin(
    shape: tuple[int, int] = (64, 64),
    color: tuple[float, float, float] = (0.7, 0.3, 0.5),
) -> np.ndarray:
    """균일한 색의 Linear RGB FG."""
    H, W = shape
    arr = np.empty((H, W, 3), dtype=np.float32)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    return arr


def _make_synthetic_composite(
    F_pure: tuple[float, float, float],
    B: tuple[float, float, float],
    alpha: np.ndarray,
) -> np.ndarray:
    """C = α·F + (1-α)·B 합성 (unmixing 검증용)."""
    F = np.asarray(F_pure, dtype=np.float32).reshape(1, 1, 3)
    Bv = np.asarray(B, dtype=np.float32).reshape(1, 1, 3)
    a3 = alpha[..., np.newaxis]
    return (a3 * F + (1.0 - a3) * Bv).astype(np.float32)


# ---------------------------------------------------------------------------
# restore_edge_color — 카테고리 1: 보존 / 비파괴
# ---------------------------------------------------------------------------


def test_restore_alpha_one_preserved():
    """alpha=1 영역의 RGB는 bit-exact 보존."""
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    fg_lin = _make_fg_lin(color=(0.7, 0.3, 0.5))
    out = restore_edge_color(fg_lin, alpha, EdgeColorRestorePreset())
    one_mask = alpha >= 1.0 - 1e-6
    assert np.array_equal(out[one_mask], fg_lin[one_mask])


def test_restore_alpha_zero_preserved():
    """alpha=0 영역의 RGB는 bit-exact 보존 (zero_mask 보호)."""
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    fg_lin = _make_fg_lin(color=(0.7, 0.3, 0.5))
    out = restore_edge_color(fg_lin, alpha, EdgeColorRestorePreset())
    zero_mask = alpha < EPS_ALPHA
    assert np.array_equal(out[zero_mask], fg_lin[zero_mask])


def test_restore_only_edge_band_modified():
    """엠 영역 (1e-4 ≤ alpha < 0.9)에서만 변경, 외 영역은 fg_lin 유지.

    extrap이 의미를 가지려면 fg_lin이 비균일해야 함 — 외부에 다른 색을
    배치하여 안쪽 색의 push 효과를 가시화.
    """
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    H, W = alpha.shape
    fg_lin = np.empty((H, W, 3), dtype=np.float32)
    fg_lin[..., 0] = 0.2  # 외부 색
    fg_lin[..., 1] = 0.2
    fg_lin[..., 2] = 0.2
    # 안쪽 solid 영역에 다른 색 (extrap 결과가 의미 있도록)
    inner = alpha >= SOLID_ALPHA_THRESHOLD
    fg_lin[inner] = np.array([0.7, 0.3, 0.5], dtype=np.float32)

    out = restore_edge_color(fg_lin, alpha, EdgeColorRestorePreset())
    # alpha=0 → 보존
    zero_mask = alpha < EPS_ALPHA
    assert np.array_equal(out[zero_mask], fg_lin[zero_mask])
    # alpha=1 → 보존
    one_mask = alpha >= SOLID_ALPHA_THRESHOLD
    assert np.array_equal(out[one_mask], fg_lin[one_mask])
    # alpha=0.5 띠 → 변경 (외부 0.2 → 안쪽 색 쪽으로 push)
    band_mask = (alpha > EPS_ALPHA) & (alpha < SOLID_ALPHA_THRESHOLD)
    assert band_mask.any()
    assert not np.allclose(out[band_mask], fg_lin[band_mask], atol=1e-6)


def test_restore_input_array_unchanged():
    """입력 fg_lin 비파괴."""
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    fg_lin = _make_fg_lin(color=(0.7, 0.3, 0.5))
    snapshot = fg_lin.copy()
    restore_edge_color(fg_lin, alpha, EdgeColorRestorePreset())
    assert np.array_equal(fg_lin, snapshot)


def test_restore_returns_new_array():
    """반환은 새 array (id 다름)."""
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    fg_lin = _make_fg_lin(color=(0.7, 0.3, 0.5))
    out = restore_edge_color(fg_lin, alpha, EdgeColorRestorePreset())
    assert out is not fg_lin


def test_restore_dtype_shape_preserved():
    """입력 dtype(float32)/shape 보존."""
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    fg_lin = _make_fg_lin(color=(0.7, 0.3, 0.5))
    out = restore_edge_color(fg_lin, alpha, EdgeColorRestorePreset())
    assert out.dtype == np.float32
    assert out.shape == fg_lin.shape


# ---------------------------------------------------------------------------
# restore_edge_color — 카테고리 2: Default (v1.5 회귀)
# ---------------------------------------------------------------------------


def test_restore_default_matches_v15_edge_extend():
    """default preset (unmix_blend=0)이 v1.5 _edge_extend와 bit-exact 등동.

    v1.5 _edge_extend(erode_px=5)의 출력과 default
    EdgeColorRestorePreset()(extend_radius_px=5, unmix_blend=0)의 출력이
    1e-5 이내 일치해야 함. 회귀 보호.
    """
    v15 = _load_v15_module()

    # 변동 있는 fg_lin과 단계적 alpha를 사용 (현실적 매트)
    rng = np.random.default_rng(seed=0)
    H, W = 96, 96
    fg_lin = rng.random((H, W, 3), dtype=np.float32) * 0.8 + 0.1
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[24:72, 24:72] = 1.0
    # smooth feather
    alpha[20:24, 24:72] = np.linspace(0.0, 1.0, 4, dtype=np.float32)[:, None]
    alpha[72:76, 24:72] = np.linspace(1.0, 0.0, 4, dtype=np.float32)[:, None]
    alpha[24:72, 20:24] = np.linspace(0.0, 1.0, 4, dtype=np.float32)[None, :]
    alpha[24:72, 72:76] = np.linspace(1.0, 0.0, 4, dtype=np.float32)[None, :]

    out_v15 = v15._edge_extend(fg_lin, alpha, erode_px=5)
    out_v16 = restore_edge_color(
        fg_lin,
        alpha,
        EdgeColorRestorePreset(extend_radius_px=5, unmix_blend=0.0),
    )

    assert np.allclose(out_v15, out_v16, atol=1e-5)


# ---------------------------------------------------------------------------
# restore_edge_color — 카테고리 3: Identity / Skip
# ---------------------------------------------------------------------------


def test_restore_zero_radius_raises():
    """extend_radius_px=0 또는 음수 → ValueError."""
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    fg_lin = _make_fg_lin()
    with pytest.raises(ValueError):
        restore_edge_color(fg_lin, alpha, EdgeColorRestorePreset(extend_radius_px=0))
    with pytest.raises(ValueError):
        restore_edge_color(fg_lin, alpha, EdgeColorRestorePreset(extend_radius_px=-1))


def test_restore_no_solid_mask_passthrough():
    """alpha 전부 < 0.9: solid_mask가 비어 있어 fg_lin 그대로 반환."""
    alpha = np.full((64, 64), 0.5, dtype=np.float32)  # 모두 0.5, solid mask 비어 있음
    fg_lin = _make_fg_lin(color=(0.4, 0.6, 0.2))
    out = restore_edge_color(fg_lin, alpha, EdgeColorRestorePreset())
    assert np.array_equal(out, fg_lin)


def test_restore_unmix_blend_zero_skips_unmixing():
    """unmix_blend=0이면 booth_bg_color=None이어도 에러 없음 (경로 B 스킵)."""
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    fg_lin = _make_fg_lin()
    out = restore_edge_color(
        fg_lin,
        alpha,
        EdgeColorRestorePreset(unmix_blend=0.0, booth_bg_color=None),
    )
    # 에러 없이 반환되며 결과는 v1.5 동등
    assert out.shape == fg_lin.shape


# ---------------------------------------------------------------------------
# restore_edge_color — 카테고리 4: Unmixing 정확성
# ---------------------------------------------------------------------------


def test_restore_unmix_recovers_pure_fg_at_high_alpha():
    """매트 합성으로 만든 합성 입력에 unmixing → 원본 FG 근사 복원.

    α≈0.99에서 unmix_trust≈1로 수렴 → 출력이 F_pure에 근접.
    """
    F_pure = (0.8, 0.2, 0.4)
    B = (0.5, 0.5, 0.5)

    H, W = 64, 64
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[16:48, 16:48] = 1.0  # 중앙 solid (>100 px)
    # 1픽셀 띠를 alpha=0.99로 (unmix_trust 거의 1, thin region)
    alpha[12, 16:48] = 0.99
    test_x = slice(16, 48)
    test_y = 12

    fg_lin = _make_synthetic_composite(F_pure, B, alpha)
    # solid 영역과 stripe 외에는 fg_lin 임의값이라도 무관
    out = restore_edge_color(
        fg_lin,
        alpha,
        EdgeColorRestorePreset(
            unmix_blend=1.0,
            booth_bg_color=B,
            alpha_floor=0.01,
        ),
    )
    # stripe pixels — F_pure에 1e-3 이내
    F_arr = np.asarray(F_pure, dtype=np.float32)
    assert np.allclose(out[test_y, test_x], F_arr, atol=1e-3)


def test_restore_unmix_alpha_floor_protection():
    """alpha < alpha_floor 영역은 unmix 신뢰도 0 → fg_unmix 적용 안 됨.

    명세 §5.2 v2: thin region에서 unmix_trust=0이면 fg_thin = fg_lin.
    여기서는 1px 띠(thin)에서 alpha=0.05 (< alpha_floor=0.1) 보호 검증.
    """
    H, W = 64, 64
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[16:48, 16:48] = 1.0
    # alpha=0.05 1px 띠 (thin region, < alpha_floor)
    alpha[12, 16:48] = 0.05

    F_pure = (0.8, 0.2, 0.4)
    B = (0.5, 0.5, 0.5)
    fg_lin = _make_synthetic_composite(F_pure, B, alpha)

    out = restore_edge_color(
        fg_lin,
        alpha,
        EdgeColorRestorePreset(
            unmix_blend=1.0,
            booth_bg_color=B,
            alpha_floor=0.1,
        ),
    )
    # thin region + unmix_trust=0 → fg_thin = fg_lin (보호 동작)
    assert np.allclose(out[12, 16:48], fg_lin[12, 16:48], atol=1e-5)


def test_restore_unmix_requires_booth_bg_color():
    """unmix_blend > 0 + booth_bg_color=None → ValueError."""
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    fg_lin = _make_fg_lin()
    with pytest.raises(ValueError):
        restore_edge_color(
            fg_lin,
            alpha,
            EdgeColorRestorePreset(unmix_blend=0.5, booth_bg_color=None),
        )


# ---------------------------------------------------------------------------
# restore_edge_color — 카테고리 5: Thin-region branching
# ---------------------------------------------------------------------------


def test_restore_thin_region_uses_unmix_path():
    """thin region (1px 띠)에서 unmix_blend>0이면 fg_thin 공식이 적용됨.

    fg_thin = unmix_trust * fg_unmix + (1 - unmix_trust) * fg_lin
    (extrap 가중치 0)
    """
    H, W = 80, 80
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[20:60, 20:60] = 1.0  # solid for solid_mask
    # 분리된 1픽셀 띠 (thin region)
    alpha[5, 30:50] = 0.99
    test_y = 5
    test_x_slice = slice(30, 50)

    F_pure = (0.7, 0.4, 0.6)
    B = (0.5, 0.5, 0.5)
    fg_lin = _make_synthetic_composite(F_pure, B, alpha)

    alpha_floor = 0.01
    out = restore_edge_color(
        fg_lin,
        alpha,
        EdgeColorRestorePreset(
            unmix_blend=1.0,
            booth_bg_color=B,
            alpha_floor=alpha_floor,
            thin_region_threshold_px=2.0,
        ),
    )

    # 기대 fg_thin 공식 (해당 픽셀)
    a_val = 0.99
    fg_unmix_expected = (
        np.asarray(fg_lin[test_y, test_x_slice], dtype=np.float32)
        - (1.0 - a_val) * np.asarray(B, dtype=np.float32)
    ) / max(a_val, alpha_floor)
    fg_unmix_expected = np.clip(fg_unmix_expected, 0.0, 1.0)
    unmix_trust = (a_val - alpha_floor) / (1.0 - alpha_floor)
    expected = (
        unmix_trust * fg_unmix_expected
        + (1.0 - unmix_trust) * fg_lin[test_y, test_x_slice]
    )
    assert np.allclose(out[test_y, test_x_slice], expected, atol=1e-5)


def test_restore_thin_region_with_unmix_disabled_v15_equivalent():
    """unmix_blend=0이면 thin region도 v1.5 _edge_extend와 동일 (extrap 적용).

    명세 §A 정정이력: default 동작은 v1.5 bit-exact 등동.
    Thin region 분기는 unmix_blend>0일 때만 작용.
    """
    v15 = _load_v15_module()

    H, W = 80, 80
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[20:60, 20:60] = 1.0
    alpha[5, 30:50] = 0.5  # thin stripe (1px wide)

    fg_lin = _make_fg_lin(shape=(H, W), color=(0.7, 0.3, 0.5))
    out_v16 = restore_edge_color(
        fg_lin,
        alpha,
        EdgeColorRestorePreset(extend_radius_px=5, unmix_blend=0.0),
    )
    out_v15 = v15._edge_extend(fg_lin, alpha, erode_px=5)
    assert np.allclose(out_v15, out_v16, atol=1e-5)


def test_restore_thick_region_uses_extrapolation():
    """두꺼운 영역의 엠 (distance ≥ threshold)은 extrap 경로가 메인."""
    H, W = 80, 80
    alpha = np.zeros((H, W), dtype=np.float32)
    # 큰 solid 안쪽으로 wide gradient — 띠 픽셀 alpha > 0.5라 distance ≥ 2 가능
    alpha[20:60, 20:60] = 1.0
    # 5픽셀 wide 띠 (alpha 0.7)
    for d in range(1, 6):
        alpha[20 - d, 20:60] = 0.7
        alpha[60 + d - 1, 20:60] = 0.7
        alpha[20:60, 20 - d] = 0.7
        alpha[20:60, 60 + d - 1] = 0.7

    F_pure = (0.7, 0.4, 0.6)
    B = (0.5, 0.5, 0.5)
    fg_lin = _make_synthetic_composite(F_pure, B, alpha)

    out_with_unmix = restore_edge_color(
        fg_lin,
        alpha,
        EdgeColorRestorePreset(
            unmix_blend=1.0,
            booth_bg_color=B,
            alpha_floor=0.01,
            thin_region_threshold_px=2.0,
        ),
    )
    out_without_unmix = restore_edge_color(
        fg_lin,
        alpha,
        EdgeColorRestorePreset(unmix_blend=0.0),
    )
    # 두꺼운 영역 안쪽 (distance ≥ 2, e.g., 4번째 띠) — 차이가 있어야 함
    # (unmix_blend=1 적용으로 fg_normal에 unmix가 add-on)
    test_y = 16  # 4번째 안쪽 띠 (distance ~4)
    diff = np.abs(out_with_unmix[test_y, 25:55] - out_without_unmix[test_y, 25:55])
    # 두 결과는 다르되 (unmix add-on 효과), 큰 차이는 아닐 수 있음
    assert diff.max() > 1e-4


# ---------------------------------------------------------------------------
# restore_edge_color — 카테고리 6: Hybrid blend
# ---------------------------------------------------------------------------


def test_restore_hybrid_partial_unmix():
    """unmix_blend=0.5: extrap-only(0.0)과 unmix-full(1.0)의 사이값."""
    H, W = 80, 80
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[20:60, 20:60] = 1.0
    # wide gradient (5px alpha=0.7)
    for d in range(1, 6):
        alpha[20 - d, 25:55] = 0.7
        alpha[60 + d - 1, 25:55] = 0.7

    F_pure = (0.7, 0.4, 0.6)
    B = (0.5, 0.5, 0.5)
    fg_lin = _make_synthetic_composite(F_pure, B, alpha)

    common_kw = dict(booth_bg_color=B, alpha_floor=0.01)
    out_extrap_only = restore_edge_color(
        fg_lin, alpha, EdgeColorRestorePreset(unmix_blend=0.0, **common_kw)
    )
    out_unmix_full = restore_edge_color(
        fg_lin, alpha, EdgeColorRestorePreset(unmix_blend=1.0, **common_kw)
    )
    out_hybrid = restore_edge_color(
        fg_lin, alpha, EdgeColorRestorePreset(unmix_blend=0.5, **common_kw)
    )
    # 두꺼운 영역 안쪽 띠에서: hybrid가 extrap_only와 unmix_full 사이에 위치
    test_y = 16  # 4번째 안쪽 띠
    test_x = slice(28, 52)
    a_lo = np.minimum(out_extrap_only[test_y, test_x], out_unmix_full[test_y, test_x])
    a_hi = np.maximum(out_extrap_only[test_y, test_x], out_unmix_full[test_y, test_x])
    h = out_hybrid[test_y, test_x]
    # hybrid가 a_lo와 a_hi 사이 (각 채널)
    assert np.all(h >= a_lo - 1e-5)
    assert np.all(h <= a_hi + 1e-5)


# ---------------------------------------------------------------------------
# restore_edge_color — 카테고리 7: 안정성
# ---------------------------------------------------------------------------


def test_restore_no_nan_inf_extreme_alpha():
    """alpha 극단값 (0, 1, 매우 작은 값) → NaN/Inf 없음."""
    H, W = 64, 64
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[16:48, 16:48] = 1.0
    alpha[10, :] = 1e-7  # 매우 작은 alpha
    alpha[12, :] = 0.5
    alpha[14, :] = 1.0

    fg_lin = _make_fg_lin(shape=(H, W))
    out = restore_edge_color(fg_lin, alpha, EdgeColorRestorePreset())
    assert np.isfinite(out).all()


def test_restore_no_nan_inf_with_unmix_at_alpha_floor():
    """alpha = alpha_floor 인 픽셀에서도 NaN/Inf 없음 (분모 polishing 검증)."""
    H, W = 64, 64
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[16:48, 16:48] = 1.0
    alpha[10, :] = 0.1  # 정확히 alpha_floor

    fg_lin = _make_fg_lin(shape=(H, W), color=(0.7, 0.3, 0.5))
    out = restore_edge_color(
        fg_lin,
        alpha,
        EdgeColorRestorePreset(
            unmix_blend=1.0,
            booth_bg_color=(0.5, 0.5, 0.5),
            alpha_floor=0.1,
        ),
    )
    assert np.isfinite(out).all()


def test_restore_clip_to_unit_range():
    """결과 RGB는 [0, 1] 범위."""
    H, W = 64, 64
    alpha = _make_alpha_solid_with_band(shape=(H, W), band_value=0.5)
    fg_lin = _make_fg_lin(shape=(H, W), color=(0.95, 0.05, 0.5))
    out = restore_edge_color(
        fg_lin,
        alpha,
        EdgeColorRestorePreset(
            unmix_blend=1.0,
            booth_bg_color=(0.5, 0.5, 0.5),
        ),
    )
    assert (out >= 0.0).all()
    assert (out <= 1.0).all()


# ---------------------------------------------------------------------------
# compose_over
# ---------------------------------------------------------------------------


def test_compose_alpha_one_returns_fg():
    """alpha=1 전체: composite == fg_premul."""
    fg_premul = _make_fg_lin(color=(0.7, 0.3, 0.5))
    bg_lin = _make_fg_lin(color=(0.1, 0.9, 0.4))
    alpha = np.ones(fg_premul.shape[:2], dtype=np.float32)
    out = compose_over(fg_premul, bg_lin, alpha)
    assert np.allclose(out, fg_premul, atol=1e-6)


def test_compose_alpha_zero_returns_bg():
    """alpha=0 전체: composite == bg_lin (fg_premul = 0이라 가정)."""
    H, W = 32, 32
    fg_premul = np.zeros((H, W, 3), dtype=np.float32)  # alpha=0이면 premul도 0
    bg_lin = _make_fg_lin(shape=(H, W), color=(0.1, 0.9, 0.4))
    alpha = np.zeros((H, W), dtype=np.float32)
    out = compose_over(fg_premul, bg_lin, alpha)
    assert np.allclose(out, bg_lin, atol=1e-6)


def test_compose_partial_alpha_blends():
    """alpha=0.5: composite = 0.5*fg_lin + 0.5*bg_lin (fg_premul = 0.5*fg_lin)."""
    H, W = 32, 32
    fg_lin = _make_fg_lin(shape=(H, W), color=(0.8, 0.2, 0.4))
    bg_lin = _make_fg_lin(shape=(H, W), color=(0.2, 0.6, 0.8))
    alpha = np.full((H, W), 0.5, dtype=np.float32)
    fg_premul = fg_lin * alpha[..., np.newaxis]
    out = compose_over(fg_premul, bg_lin, alpha)
    expected = 0.5 * fg_lin + 0.5 * bg_lin
    assert np.allclose(out, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# light_wrap
# ---------------------------------------------------------------------------


def test_wrap_intensity_zero_returns_input():
    """intensity=0: composite 변경 없음 (identity skip)."""
    composite = _make_fg_lin(color=(0.5, 0.5, 0.5))
    bg_lin = _make_fg_lin(color=(0.1, 0.8, 0.3))
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    out = light_wrap(composite, bg_lin, alpha, LightWrapPreset(intensity=0.0))
    assert np.array_equal(out, composite)


def test_wrap_alpha_zero_no_band():
    """alpha=0 전체: wrap_band 비어 있음 → 변화 없음."""
    H, W = 64, 64
    composite = _make_fg_lin(shape=(H, W), color=(0.5, 0.5, 0.5))
    bg_lin = _make_fg_lin(shape=(H, W), color=(0.1, 0.8, 0.3))
    alpha = np.zeros((H, W), dtype=np.float32)
    out = light_wrap(composite, bg_lin, alpha, LightWrapPreset(intensity=0.5))
    assert np.allclose(out, composite, atol=1e-6)


def test_wrap_directional_shift_changes_output():
    """light_direction != None: 균일 wrap과 다른 결과 (비균일 BG에서).

    Directional shift는 bg_blur를 translate하는 효과 — bg_lin이 균일하면
    shift 후도 동일하므로, 비균일 BG로 검증.
    """
    H, W = 96, 96
    composite = _make_fg_lin(shape=(H, W), color=(0.5, 0.5, 0.5))
    # 좌→우 그라디언트 BG (각 채널)
    bg_lin = np.empty((H, W, 3), dtype=np.float32)
    grad = np.linspace(0.0, 1.0, W, dtype=np.float32)
    bg_lin[..., 0] = grad[None, :]
    bg_lin[..., 1] = grad[None, :] * 0.6
    bg_lin[..., 2] = (1.0 - grad)[None, :]
    alpha = _make_alpha_solid_with_band(shape=(H, W), band_value=0.5)
    out_uniform = light_wrap(
        composite, bg_lin, alpha,
        LightWrapPreset(intensity=0.5, chroma_damp=0.0, light_direction=None),
    )
    out_directional = light_wrap(
        composite, bg_lin, alpha,
        LightWrapPreset(
            intensity=0.5, chroma_damp=0.0, light_direction=(0.5, -0.5),
        ),
    )
    assert not np.allclose(out_uniform, out_directional, atol=1e-5)


def test_wrap_chroma_damp_reduces_high_chroma():
    """고채도 composite 영역에서 chroma_damp가 클수록 wrap 약화."""
    H, W = 96, 96
    # 고채도 composite (R=1.0, G=B=0)
    composite = np.zeros((H, W, 3), dtype=np.float32)
    composite[..., 0] = 0.9  # 강한 빨강
    bg_lin = _make_fg_lin(shape=(H, W), color=(0.1, 0.8, 0.1))  # 녹색 BG
    alpha = _make_alpha_solid_with_band(shape=(H, W), band_value=0.5)
    out_no_damp = light_wrap(
        composite, bg_lin, alpha,
        LightWrapPreset(intensity=0.5, chroma_damp=0.0),
    )
    out_damp = light_wrap(
        composite, bg_lin, alpha,
        LightWrapPreset(intensity=0.5, chroma_damp=1.0),
    )
    # chroma_damp=1이면 wrap 적용량이 chroma_damp=0보다 작음 (≈ composite에 더 가까움)
    diff_no_damp = np.abs(out_no_damp - composite).mean()
    diff_damp = np.abs(out_damp - composite).mean()
    assert diff_damp < diff_no_damp


def test_wrap_dtype_shape_preserved():
    """입력 dtype/shape 보존."""
    composite = _make_fg_lin(color=(0.5, 0.5, 0.5))
    bg_lin = _make_fg_lin(color=(0.1, 0.8, 0.3))
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    out = light_wrap(composite, bg_lin, alpha, LightWrapPreset())
    assert out.dtype == np.float32
    assert out.shape == composite.shape


# ---------------------------------------------------------------------------
# edge_blend
# ---------------------------------------------------------------------------


def test_blend_zero_returns_input():
    """blend_px=0: composite, alpha 모두 변경 없음."""
    composite = _make_fg_lin(color=(0.5, 0.5, 0.5))
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    out_c, out_a = edge_blend(composite, alpha, EdgeBlendPreset(blend_px=0.0))
    assert np.array_equal(out_c, composite)
    assert np.array_equal(out_a, alpha)


def test_blend_alpha_uniform_one_no_change():
    """alpha=1 전체: inner_edge=0 → 변화 없음."""
    H, W = 64, 64
    composite = _make_fg_lin(shape=(H, W), color=(0.5, 0.5, 0.5))
    alpha = np.ones((H, W), dtype=np.float32)
    out_c, out_a = edge_blend(composite, alpha, EdgeBlendPreset(blend_px=2.0))
    assert np.allclose(out_c, composite, atol=1e-6)
    assert np.allclose(out_a, alpha, atol=1e-6)


def test_blend_alpha_uniform_zero_no_change():
    """alpha=0 전체: inner_edge=0 → 변화 없음."""
    H, W = 64, 64
    composite = _make_fg_lin(shape=(H, W), color=(0.5, 0.5, 0.5))
    alpha = np.zeros((H, W), dtype=np.float32)
    out_c, out_a = edge_blend(composite, alpha, EdgeBlendPreset(blend_px=2.0))
    assert np.allclose(out_c, composite, atol=1e-6)
    assert np.allclose(out_a, alpha, atol=1e-6)


def test_blend_alpha_half_full_blur():
    """alpha=0.5 전체: inner_edge=1 → 전체 blur 적용."""
    H, W = 64, 64
    rng = np.random.default_rng(seed=1)
    composite = rng.random((H, W, 3), dtype=np.float32)
    alpha = np.full((H, W), 0.5, dtype=np.float32)
    out_c, out_a = edge_blend(composite, alpha, EdgeBlendPreset(blend_px=2.0))
    # blur가 전체 적용 → 최소값/최대값 범위가 좁아짐
    assert out_c.std() < composite.std()
    # alpha는 균일이라 blur 후에도 거의 변화 없음
    assert np.allclose(out_a, alpha, atol=1e-3)


def test_blend_alpha_channel_blurred():
    """v1.5와 다름: 출력 alpha가 blur됨 (hard edge → soft gradient)."""
    H, W = 64, 64
    composite = _make_fg_lin(shape=(H, W), color=(0.5, 0.5, 0.5))
    # Hard alpha edge: 좌측 절반 0, 우측 절반 1
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[:, W // 2 :] = 1.0
    out_c, out_a = edge_blend(composite, alpha, EdgeBlendPreset(blend_px=3.0))
    # 경계 부근에 (alpha=0.5)에서 inner_edge=1 → blur됨 → 출력 alpha 중간값 존재
    boundary_alpha = out_a[:, W // 2 - 3 : W // 2 + 3]
    assert (boundary_alpha > 0.05).any()
    assert (boundary_alpha < 0.95).any()


def test_blend_returns_tuple():
    """반환은 (composite, alpha) 튜플."""
    composite = _make_fg_lin(color=(0.5, 0.5, 0.5))
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    out = edge_blend(composite, alpha, EdgeBlendPreset())
    assert isinstance(out, tuple)
    assert len(out) == 2


def test_blend_dtype_shape_preserved():
    """입력 dtype/shape 보존."""
    composite = _make_fg_lin(color=(0.5, 0.5, 0.5))
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    out_c, out_a = edge_blend(composite, alpha, EdgeBlendPreset())
    assert out_c.dtype == np.float32
    assert out_c.shape == composite.shape
    assert out_a.dtype == np.float32
    assert out_a.shape == alpha.shape
