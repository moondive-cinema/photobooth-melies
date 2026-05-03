"""Sanity tests for edge_processing (Phase 3+4 v1.6 + fix 2026-05-03).

restore_edge_color, compose_over, light_wrap, outer_halo, edge_blend 단위 검증.

회귀 테스트:
- `test_restore_default_matches_v15_edge_extend`: v1.5 `_edge_extend`와
  default preset 결과의 bit-exact 등동성 확인 (importlib + _archive).
- `test_halo_matches_v16_initial_light_wrap`: v1.6 초기 dilate-based light_wrap의
  inline reference 구현 (`_v16_initial_light_wrap_reference`)과 fix 후
  `outer_halo`의 등동성 확인. archive 부재와 무관.
"""

import cv2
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
    OuterHaloPreset,
    _chroma_attenuation,
    compose_over,
    edge_blend,
    light_wrap,
    outer_halo,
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
# v1.6 초기 light_wrap inline reference (outer_halo 회귀 보호용)
# ---------------------------------------------------------------------------
#
# Phase 3+4 fix (2026-05-03) 이전의 light_wrap 알고리즘 — dilate-based로
# 매트 바깥 띠에 BG 색을 가산하던 동작. fix 후에는 `outer_halo` 함수와 등동.
#
# 본 reference 함수는 `test_halo_matches_v16_initial_light_wrap`에서
# `outer_halo`와 결과 비교하여 회귀 보호. archive 부재와 무관하게 동작.
# `_chroma_attenuation`은 본 fix 범위 외이므로 src에서 import해서 사용
# (chroma_attn 자체의 회귀는 별도 테스트로 보호).


def _v16_initial_light_wrap_reference(
    composite_premul: np.ndarray,
    bg_lin: np.ndarray,
    alpha: np.ndarray,
    preset: LightWrapPreset,
) -> np.ndarray:
    """v1.6 초기 light_wrap (dilate-based) reference 구현.

    fix 이전 알고리즘. dilate를 사용해 매트 바깥 띠에 적용하던 본질을
    유지. fix 후 `outer_halo`와 등동해야 함.
    """
    composite_f32 = np.asarray(composite_premul, dtype=np.float32)
    if preset.intensity <= 0.0:
        return composite_f32.copy()

    bg_lin_f32 = np.asarray(bg_lin, dtype=np.float32)
    alpha_f32 = np.asarray(alpha, dtype=np.float32)

    sigma = max(preset.width_px / 3.0, 0.1)
    bg_blur = cv2.GaussianBlur(bg_lin_f32, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)

    if preset.light_direction is not None:
        dx, dy = preset.light_direction
        M = np.float32(
            [[1, 0, dx * preset.width_px], [0, 1, dy * preset.width_px]]
        )
        H, W = bg_blur.shape[:2]
        bg_blur = cv2.warpAffine(
            bg_blur, M, (W, H), borderMode=cv2.BORDER_REFLECT_101
        )

    kernel = np.ones((preset.width_px * 2 + 1, preset.width_px * 2 + 1), np.uint8)
    alpha_uint8 = (alpha_f32 * 255).astype(np.uint8)
    alpha_dilated = cv2.dilate(alpha_uint8, kernel, iterations=1) / 255.0
    wrap_band = np.clip(alpha_dilated - alpha_f32, 0.0, 1.0)

    if preset.chroma_damp > 0.0:
        chroma_attn = _chroma_attenuation(
            composite_f32, alpha_f32, wrap_band, preset.chroma_damp
        )
    else:
        chroma_attn = 1.0

    wrap_layer = (
        bg_blur * wrap_band[..., np.newaxis] * preset.intensity * chroma_attn
    )
    composite_out = composite_f32 + wrap_layer * (
        1.0 - preset.screen_ratio * composite_f32
    )
    return np.clip(composite_out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# v1.6 fix (F1-F4) light_wrap inline reference (falloff_softness 회귀 보호용)
# ---------------------------------------------------------------------------
#
# Phase 3+4 fix2 (F4.5, falloff_softness 도입) 이전의 light_wrap 알고리즘 —
# erode-based wrap_band를 hard 0/1 transition 그대로 사용. fix2 후에는
# `falloff_softness=0` 분기 (skip path)와 등동해야 함.
#
# 회귀 테스트는 archive 무관 — inline 재구현. `_chroma_attenuation`은
# fix2 범위 외이므로 src에서 import해서 사용.


def _v16_fix_light_wrap_reference(
    composite_premul: np.ndarray,
    bg_lin: np.ndarray,
    alpha: np.ndarray,
    preset: LightWrapPreset,
) -> np.ndarray:
    """F4 시점 (fix.md F1-F4 완료, falloff 도입 전) light_wrap reference.

    erode-based wrap_band를 falloff 처리 없이 그대로 사용. fix2 진입 후
    `falloff_softness=0` 분기 (skip path) 결과와 bit-exact 등동해야 함.
    """
    composite_f32 = np.asarray(composite_premul, dtype=np.float32)
    if preset.intensity <= 0.0:
        return composite_f32.copy()

    bg_lin_f32 = np.asarray(bg_lin, dtype=np.float32)
    alpha_f32 = np.asarray(alpha, dtype=np.float32)

    sigma = max(preset.width_px / 3.0, 0.1)
    bg_blur = cv2.GaussianBlur(bg_lin_f32, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)

    if preset.light_direction is not None:
        dx, dy = preset.light_direction
        M = np.float32(
            [[1, 0, dx * preset.width_px], [0, 1, dy * preset.width_px]]
        )
        H, W = bg_blur.shape[:2]
        bg_blur = cv2.warpAffine(
            bg_blur, M, (W, H), borderMode=cv2.BORDER_REFLECT_101
        )

    # F4 시점: erode-based wrap_band, falloff 없음
    kernel = np.ones((preset.width_px * 2 + 1, preset.width_px * 2 + 1), np.uint8)
    alpha_uint8 = (alpha_f32 * 255).astype(np.uint8)
    alpha_eroded = cv2.erode(alpha_uint8, kernel, iterations=1) / 255.0
    wrap_band = np.clip(alpha_f32 - alpha_eroded, 0.0, 1.0)

    if preset.chroma_damp > 0.0:
        chroma_attn = _chroma_attenuation(
            composite_f32, alpha_f32, wrap_band, preset.chroma_damp
        )
    else:
        chroma_attn = 1.0

    wrap_layer = (
        bg_blur * wrap_band[..., np.newaxis] * preset.intensity * chroma_attn
    )
    composite_out = composite_f32 + wrap_layer * (
        1.0 - preset.screen_ratio * composite_f32
    )
    return np.clip(composite_out, 0.0, 1.0).astype(np.float32)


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
    """alpha=0 전체: wrap_band 비어 있음 → 변화 없음.

    fix 후 (erode-based): erode(zeros) = zeros, alpha - eroded = 0 →
    wrap_band=0 (변경 없음). 결과는 이전 (dilate-based)과 등동하지만
    알고리즘 경로가 다르므로 명시 갱신.
    """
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


# ── light_wrap 정정 검증 (fix 2026-05-03) ────────────────────────────────────


def test_wrap_applied_to_inner_band_only():
    """light_wrap이 매트 안쪽 띠에만 적용되는지 검증 (v1.6 fix 핵심).

    Setup: 큰 alpha=1 사각형 + 빨간 단일 BG, intensity=0.5.
    Expected:
    - 매트 깊은 안쪽 (중심) → 변화 없음 (eroded=1, wrap_band=0)
    - 매트 안쪽 엣지 (사각형 외곽 안쪽 띠) → BG 색 가산 (wrap_band > 0)
    - 매트 바깥 (alpha=0) → 변화 없음 (BG 영역 보호)

    회귀 보호 — light_wrap이 outer halo로 다시 회귀하지 않도록.
    """
    H, W = 96, 96
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[24:72, 24:72] = 1.0  # 48×48 sqaure (≥ width_px*2 깊이)

    composite = _make_fg_lin(shape=(H, W), color=(0.4, 0.4, 0.4))
    bg_lin = np.zeros((H, W, 3), dtype=np.float32)
    bg_lin[..., 0] = 0.9  # red BG
    out = light_wrap(
        composite, bg_lin, alpha,
        LightWrapPreset(width_px=8, intensity=0.5, chroma_damp=0.0),
    )

    # 매트 깊은 안쪽 (eroded=1 → wrap_band=0): 중앙 16×16 (모든 변에서 16px 안쪽)
    deep_inner = out[40:56, 40:56]
    deep_inner_in = composite[40:56, 40:56]
    assert np.allclose(deep_inner, deep_inner_in, atol=1e-6)

    # 매트 안쪽 엣지 (alpha=1이지만 eroded=0 영역, e.g., 외곽 한 칸): 변경됨
    inner_edge_y = 24  # 사각형 상단 1px (alpha=1, 위쪽 인접 alpha=0)
    inner_edge_x = slice(28, 68)
    edge_diff = np.abs(out[inner_edge_y, inner_edge_x] - composite[inner_edge_y, inner_edge_x])
    assert edge_diff.max() > 1e-3

    # 매트 바깥 (alpha=0) 영역: bit-exact 보존
    outer_mask = alpha < 1e-6
    assert np.array_equal(out[outer_mask], composite[outer_mask])


def test_wrap_does_not_affect_bg_region():
    """light_wrap의 alpha=0 BG 영역 bit-exact 보호 (v1.6 fix의 핵심 invariant).

    이전 (v1.6 초기 dilate-based)에서는 매트 바깥 띠에 BG 색이 덧입혀져
    이 invariant가 위반되었음. erode-based 정정으로 자동 보호.
    """
    H, W = 96, 96
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[24:72, 24:72] = 1.0

    composite = _make_fg_lin(shape=(H, W), color=(0.4, 0.4, 0.4))
    bg_lin = np.zeros((H, W, 3), dtype=np.float32)
    bg_lin[..., 0] = 0.9
    out = light_wrap(
        composite, bg_lin, alpha,
        LightWrapPreset(width_px=8, intensity=0.5, chroma_damp=0.0),
    )

    # alpha=0 영역 전체에서 입력과 bit-exact 일치
    bg_mask = alpha < 1e-6
    assert np.array_equal(out[bg_mask], composite[bg_mask])


def test_wrap_chroma_damp_compatibility_after_erode():
    """chroma_damp가 erode-based wrap_band와 정상 호환됨을 검증.

    _chroma_attenuation은 inner_eroded 경계 띠에서 chroma proxy 측정 →
    blur로 wrap band 영역으로 확산. fix로 wrap_band 위치가 안쪽으로 이동했지만
    chroma 측정 영역과 wrap_band가 모두 매트 안쪽에 있어 공간적으로 가까움 →
    chroma 감쇠가 정상 작동.

    Setup: 고채도 composite (예: 빨간 옷) + 다른 색 BG.
    Expected: chroma_damp=1.0이 chroma_damp=0.0보다 wrap 적용량이 작음.
    """
    H, W = 96, 96
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[24:72, 24:72] = 1.0

    # 고채도 composite (빨간 인물)
    composite = np.zeros((H, W, 3), dtype=np.float32)
    composite[..., 0] = 0.9
    bg_lin = np.zeros((H, W, 3), dtype=np.float32)
    bg_lin[..., 1] = 0.7  # 녹색 BG
    out_no_damp = light_wrap(
        composite, bg_lin, alpha,
        LightWrapPreset(width_px=8, intensity=0.5, chroma_damp=0.0),
    )
    out_damp = light_wrap(
        composite, bg_lin, alpha,
        LightWrapPreset(width_px=8, intensity=0.5, chroma_damp=1.0),
    )

    # chroma_damp=1 → wrap 약화 → composite에 더 가까움
    diff_no_damp = np.abs(out_no_damp - composite).sum()
    diff_damp = np.abs(out_damp - composite).sum()
    assert diff_damp < diff_no_damp


# ── light_wrap falloff_softness (fix2 F4.5) ─────────────────────────────────


def test_wrap_falloff_zero_matches_v16_fix_baseline():
    """falloff_softness=0: distance transform 기반 wrap_band가 F4 시점
    erode 기반 결과와 1px 이내 등동 (RGB delta mean < 0.005, max < 0.05).

    회귀 보호 — falloff_softness 도입이 기존 동작 깨지 않음 보장.
    bit-exact 비교 불가: distance transform과 erode는 morphological distance
    측정 방식이 미세하게 다름 (이산화 차이로 1px 이내 경계 위치 변동 가능).

    회귀 검증 목적: "skip path 분기 동작" — 본 테스트는 binary alpha만 사용.
    gradient alpha boundary (예: 헤어 매트)에서는 erode (binary minimum)와
    distance transform (모든 alpha > 0을 foreground 처리) 사이 알고리즘적
    차이가 본질적으로 발생하므로 별도 시각 검증 영역.
    """
    # 256² 이미지 + 128² 매트 — perimeter 1px line이 전체의 ~0.78% (명세
    # tolerance 2의 1% 한계 안). 작은 매트에서는 boundary 비율이 본질적으로
    # 높아 tolerance 위반 가능 → 현실적 매트 크기로 검증.
    H, W = 256, 256
    rng = np.random.default_rng(seed=7)
    composite = rng.random((H, W, 3), dtype=np.float32) * 0.7 + 0.1
    bg_lin = rng.random((H, W, 3), dtype=np.float32) * 0.6 + 0.1
    # Binary alpha만 사용 (gradient 없음)
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[64:192, 64:192] = 1.0

    preset = LightWrapPreset(
        width_px=8, intensity=0.4, screen_ratio=0.65, chroma_damp=0.4,
        falloff_softness=0.0,  # hard step path
    )

    out_v16_fix_ref = _v16_fix_light_wrap_reference(
        composite, bg_lin, alpha, preset
    )
    out_current = light_wrap(composite, bg_lin, alpha, preset)
    diff_full = np.abs(out_v16_fix_ref - out_current)  # (H, W, 3)

    # Tolerance 1: 평균 차이 작음 (광범위 동등성)
    assert diff_full.mean() < 0.005, (
        f"mean diff {diff_full.mean():.6f} exceeds 0.005"
    )

    # Per-pixel max diff for spatial invariants ((H, W) shape)
    diff_px = diff_full.max(axis=-1)

    # Tolerance 2: 큰 차이 픽셀이 전체의 1% 미만 (boundary 1px line에 한정)
    big_diff = diff_px > 0.05
    big_ratio = big_diff.sum() / diff_px.size
    assert big_ratio < 0.01, (
        f"big-diff pixel ratio {big_ratio:.4f} exceeds 0.01"
    )

    # Tolerance 3: 큰 차이가 매트 외곽 인근 (≤ width_px+2)에 공간 국한
    # 매트 깊은 안쪽에 큰 차이 → 알고리즘 결함 신호 (boundary 차이가 아님)
    alpha_uint8 = (alpha * 255).astype(np.uint8)
    inside_dist = cv2.distanceTransform(alpha_uint8, cv2.DIST_L2, 5)
    edge_zone = (inside_dist > 0) & (inside_dist <= preset.width_px + 2)
    big_outside_edge = (big_diff & ~edge_zone).sum()
    assert big_outside_edge == 0, (
        f"{big_outside_edge} big-diff pixels found outside matte edge zone "
        f"(deeper than width_px+2={preset.width_px + 2}px)"
    )


def test_wrap_falloff_softens_inner_edge():
    """falloff_softness > 0: wrap_band가 매트 안쪽 깊이로 가면서 부드럽게
    fade되는지 검증 (distance transform 기반 일방향 falloff).

    Setup: 큰 매트 (사각형 alpha=1, 충분한 안쪽 깊이) + BG 단일 + intensity=0.3.
    두 run 비교:
    - hard (falloff=0): 매트 외곽 ~width_px까지 wrap=1, 그 안쪽으로 wrap=0
      → step function (인접 픽셀 큰 차이)
    - soft (falloff=0.5): 매트 외곽~hard_radius까지 wrap=1, hard_radius~
      soft_radius 구간에서 부드럽게 1→0 fade → linear gradient (인접 픽셀
      작은 차이)

    검증: 매트 외곽 방향 1D profile (y=20~32, x=50 column) 추출 후
    인접 행 간 RGB max diff. soft run의 max diff < hard run의 max diff.

    중요: 두 run 모두 매트 외곽 (alpha 경계)에서는 wrap=1로 시작 → falloff은
    매트 안쪽 방향으로만 작용 (광학적 spill 시작점 sharp 보존).
    """
    H, W = 100, 100
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[20:80, 20:80] = 1.0  # 큰 매트 (안쪽 깊이 30px 확보)
    composite = _make_fg_lin(shape=(H, W), color=(0.4, 0.4, 0.4))
    bg_lin = np.zeros((H, W, 3), dtype=np.float32)
    bg_lin[..., 0] = 0.9

    preset_hard = LightWrapPreset(
        width_px=8, intensity=0.3, chroma_damp=0.0, falloff_softness=0.0,
    )
    preset_soft = LightWrapPreset(
        width_px=8, intensity=0.3, chroma_damp=0.0, falloff_softness=0.5,
    )
    out_hard = light_wrap(composite, bg_lin, alpha, preset_hard)
    out_soft = light_wrap(composite, bg_lin, alpha, preset_soft)

    # 매트 외곽 (y=20)~안쪽 깊이 (y=32) 1D 프로파일, x=50 column
    hard_profile = out_hard[20:33, 50, :]  # (13, 3)
    soft_profile = out_soft[20:33, 50, :]

    # 인접 행 간 RGB max diff (12 transitions)
    hard_max_step = np.abs(np.diff(hard_profile, axis=0)).max()
    soft_max_step = np.abs(np.diff(soft_profile, axis=0)).max()

    # soft의 max step이 hard의 max step보다 명확히 작음
    assert soft_max_step < hard_max_step
    # 추가 검증: hard는 step function이라 max step이 큼 (~BG 채널 차이 수준)
    assert hard_max_step > 0.1
    # soft는 부드러운 gradient라 max step이 작음
    assert soft_max_step < 0.1


def test_wrap_falloff_preserves_bg_invariant_at_default():
    """falloff_softness=0.25 (default)에서도 alpha=0 영역 bit-exact 보존.

    F1-F4 핵심 invariant (test_wrap_does_not_affect_bg_region)가 falloff
    도입 후에도 유지되는지 검증. fix2 §3.1.2의 alpha 마스킹 (* alpha_f32)
    효과 확인. GaussianBlur가 wrap_band를 매트 외곽으로 spread하더라도
    `* alpha_f32`로 차단되어 BG 영역 보호.

    이전 (v1.6 초기 dilate-based)에서는 매트 바깥 띠에 BG 색이 덧입혀져
    이 invariant가 위반되었음. fix2의 mask path도 같은 invariant를 유지해야 함.
    """
    H, W = 96, 96
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[24:72, 24:72] = 1.0  # alpha=0 외곽 + alpha=1 내부

    composite = _make_fg_lin(shape=(H, W), color=(0.4, 0.4, 0.4))
    bg_lin = np.zeros((H, W, 3), dtype=np.float32)
    bg_lin[..., 0] = 0.9
    out = light_wrap(
        composite, bg_lin, alpha,
        LightWrapPreset(
            width_px=8, intensity=0.5, chroma_damp=0.0, falloff_softness=0.25,
        ),
    )

    # alpha=0 영역 (외곽)에서 입력과 bit-exact 일치
    bg_mask = alpha < 1e-6
    assert np.array_equal(out[bg_mask], composite[bg_mask])


# ---------------------------------------------------------------------------
# outer_halo (Phase 4 fix — default OFF)
# ---------------------------------------------------------------------------


def test_halo_intensity_zero_returns_input():
    """OuterHaloPreset.intensity=0 (default): identity skip.

    default preset이 OFF 상태인지 검증. 명시적으로 켜지 않으면 outer_halo가
    합성 결과를 변경하지 않음.
    """
    H, W = 96, 96
    composite = _make_fg_lin(shape=(H, W), color=(0.5, 0.5, 0.5))
    bg_lin = _make_fg_lin(shape=(H, W), color=(0.1, 0.8, 0.3))
    alpha = _make_alpha_solid_with_band(shape=(H, W), band_value=0.5)
    out = outer_halo(composite, bg_lin, alpha, OuterHaloPreset())  # default OFF
    assert np.array_equal(out, composite)


def test_halo_applied_to_outer_band_only():
    """outer_halo가 매트 바깥 띠에만 적용되는지 검증.

    Setup: alpha=1 사각형 + 빨간 BG, halo intensity=0.4.
    Expected:
    - 매트 안쪽 (alpha=1) → 변화 없음 (halo_band=0)
    - 매트 바깥 띠 (alpha=0이지만 dilated=1 영역) → BG 색 가산
    - BG 깊은 곳 (dilated=0) → 변화 없음
    """
    H, W = 96, 96
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[32:64, 32:64] = 1.0  # 32×32 사각형

    composite = _make_fg_lin(shape=(H, W), color=(0.4, 0.4, 0.4))
    bg_lin = np.zeros((H, W, 3), dtype=np.float32)
    bg_lin[..., 0] = 0.9
    out = outer_halo(
        composite, bg_lin, alpha,
        OuterHaloPreset(width_px=8, intensity=0.4, chroma_damp=0.0),
    )

    # 매트 안쪽 (alpha=1) → 변화 없음
    inner_mask = alpha >= 1.0 - 1e-6
    assert np.array_equal(out[inner_mask], composite[inner_mask])

    # 매트 바깥 인접 띠 (alpha=0이지만 width_px=8 안쪽) → 변경
    # 사각형 위쪽 1px 인접 (y=31, x=32..63): dilated=1, alpha=0 → halo_band=1
    edge_diff = np.abs(out[31, 32:64] - composite[31, 32:64])
    assert edge_diff.max() > 1e-3

    # BG 깊은 곳 (사각형에서 width_px+ 거리) → 변화 없음
    deep_bg_y = 0  # y=0은 사각형 위쪽 32px → width_px=8 너머
    assert np.array_equal(out[deep_bg_y, :], composite[deep_bg_y, :])


def test_halo_alpha_zero_no_band():
    """alpha=0 전체: dilate(zeros)=zeros → halo_band=0 → 변화 없음."""
    H, W = 64, 64
    composite = _make_fg_lin(shape=(H, W), color=(0.5, 0.5, 0.5))
    bg_lin = _make_fg_lin(shape=(H, W), color=(0.1, 0.8, 0.3))
    alpha = np.zeros((H, W), dtype=np.float32)
    out = outer_halo(composite, bg_lin, alpha, OuterHaloPreset(intensity=0.5))
    assert np.allclose(out, composite, atol=1e-6)


def test_halo_alpha_one_no_band():
    """alpha=1 전체: dilate(ones)=ones → halo_band=0 → 변화 없음."""
    H, W = 64, 64
    composite = _make_fg_lin(shape=(H, W), color=(0.5, 0.5, 0.5))
    bg_lin = _make_fg_lin(shape=(H, W), color=(0.1, 0.8, 0.3))
    alpha = np.ones((H, W), dtype=np.float32)
    out = outer_halo(composite, bg_lin, alpha, OuterHaloPreset(intensity=0.5))
    assert np.allclose(out, composite, atol=1e-6)


def test_halo_dtype_shape_preserved():
    """입력 dtype/shape 보존."""
    composite = _make_fg_lin(color=(0.5, 0.5, 0.5))
    bg_lin = _make_fg_lin(color=(0.1, 0.8, 0.3))
    alpha = _make_alpha_solid_with_band(band_value=0.5)
    out = outer_halo(
        composite, bg_lin, alpha, OuterHaloPreset(intensity=0.3)
    )
    assert out.dtype == np.float32
    assert out.shape == composite.shape


def test_halo_matches_v16_initial_light_wrap():
    """outer_halo (intensity > 0)는 v1.6 초기 light_wrap과 1e-5 이내 등동.

    회귀 보호 — outer_halo 알고리즘이 의도치 않게 변경되지 않도록.
    inline reference 함수 (`_v16_initial_light_wrap_reference`)와 fix 후
    `outer_halo`의 결과를 동일 입력으로 비교. archive 부재와 무관하게 동작.
    """
    H, W = 96, 96
    rng = np.random.default_rng(seed=42)
    composite = rng.random((H, W, 3), dtype=np.float32) * 0.7 + 0.1
    bg_lin = rng.random((H, W, 3), dtype=np.float32) * 0.6 + 0.1
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[24:72, 24:72] = 1.0
    alpha[20:24, 24:72] = np.linspace(0.0, 1.0, 4, dtype=np.float32)[:, None]
    alpha[72:76, 24:72] = np.linspace(1.0, 0.0, 4, dtype=np.float32)[:, None]

    # OuterHaloPreset과 LightWrapPreset은 필드 동일 (default intensity만 차이)
    halo_preset = OuterHaloPreset(
        width_px=8, intensity=0.4, screen_ratio=0.65, chroma_damp=0.4,
    )
    wrap_preset = LightWrapPreset(
        width_px=8, intensity=0.4, screen_ratio=0.65, chroma_damp=0.4,
    )
    out_halo = outer_halo(composite, bg_lin, alpha, halo_preset)
    out_v16_ref = _v16_initial_light_wrap_reference(
        composite, bg_lin, alpha, wrap_preset
    )
    assert np.allclose(out_halo, out_v16_ref, atol=1e-5)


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
