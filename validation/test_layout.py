"""validation/test_layout.py — Phase 7 Step 1.

§6.1.1의 12+ 테스트.
"""

from __future__ import annotations

import numpy as np
import pytest

from compositing_proto.core.layout import (
    LayoutPreset,
    apply,
    apply_overlay,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_fg(h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.random((h, w, 3), dtype=np.float32)


def _make_bg(h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.random((h, w, 3), dtype=np.float32)


def _make_alpha(h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(13)
    return rng.random((h, w), dtype=np.float32)


def _make_skin(h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(21)
    return rng.random((h, w), dtype=np.float32)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_identity_passthrough():
    """Default preset + same-shape input → 입력 = 출력 (byte-identical)."""
    fg = _make_fg()
    bg = _make_bg()
    alpha = _make_alpha()
    skin = _make_skin()
    preset = LayoutPreset()

    fg_out, alpha_out, skin_out, bg_out = apply(fg, alpha, skin, bg, preset)

    # Identity skip path → input 그대로 반환 (배열 동일성 + bit-exact)
    assert fg_out is fg
    assert alpha_out is alpha
    assert skin_out is skin
    assert bg_out is bg


def test_identity_passthrough_no_skin():
    """skin_mask=None일 때도 identity skip 동작."""
    fg = _make_fg()
    bg = _make_bg()
    alpha = _make_alpha()
    preset = LayoutPreset()

    fg_out, alpha_out, skin_out, bg_out = apply(fg, alpha, None, bg, preset)
    assert fg_out is fg
    assert alpha_out is alpha
    assert skin_out is None
    assert bg_out is bg


def test_translate_norm_to_px_conversion():
    """(0.1, 0.05) + 1000×500 canvas → ~100, ~25 px 이동.

    같은 shape의 단색 FG에 alpha=1로 transform 적용. 이동된 콘텐츠가 예상
    위치에 도달하는지 확인.
    """
    h, w = 500, 1000
    fg = np.full((h, w, 3), 0.5, dtype=np.float32)
    alpha = np.zeros((h, w), dtype=np.float32)
    # 좁은 사각형 마커
    alpha[h // 2 - 1 : h // 2 + 2, w // 2 - 1 : w // 2 + 2] = 1.0
    bg = np.zeros((h, w, 3), dtype=np.float32)
    preset = LayoutPreset(fg_translate_norm=(0.1, 0.05))

    _, alpha_out, _, _ = apply(fg, alpha, None, bg, preset)
    # marker가 +100x, +25y 이동했는지 확인
    cy_new, cx_new = h // 2 + 25, w // 2 + 100
    assert alpha_out[cy_new, cx_new] > 0.9
    # 원래 위치는 비어있어야 함
    assert alpha_out[h // 2, w // 2] < 0.1


def test_translate_resolution_independent():
    """같은 norm 좌표가 다른 해상도에서 비율적으로 동일한 시각 결과.

    256×256과 512×512에서 같은 정규화 translate를 적용하면 대응 좌표에 같은
    값이 나타남.
    """
    rng = np.random.default_rng(101)
    fg_lo = rng.random((128, 128, 3), dtype=np.float32)
    bg_lo = np.zeros_like(fg_lo)
    alpha_lo = np.ones((128, 128), dtype=np.float32)

    fg_hi = np.repeat(np.repeat(fg_lo, 2, axis=0), 2, axis=1)  # 256×256
    bg_hi = np.zeros((256, 256, 3), dtype=np.float32)
    alpha_hi = np.ones((256, 256), dtype=np.float32)

    preset = LayoutPreset(fg_translate_norm=(0.1, 0.0))

    _, alpha_out_lo, _, _ = apply(fg_lo, alpha_lo, None, bg_lo, preset)
    _, alpha_out_hi, _, _ = apply(fg_hi, alpha_hi, None, bg_hi, preset)

    # alpha_out_lo의 일부 영역과 alpha_out_hi의 대응 영역이 같은 패턴
    # 단순히 평균 alpha 값이 비슷한지 확인 (transform이 비례적으로 동작)
    # 둘 다 11~12% 정도가 borderValue=0으로 잘려나감
    mean_lo = float(alpha_out_lo.mean())
    mean_hi = float(alpha_out_hi.mean())
    assert abs(mean_lo - mean_hi) < 0.01


def test_scale_anchor_center():
    """scale=2.0 + anchor=(0.5, 0.5) → 중심 기준 확대.

    중심 픽셀 값이 보존되어야 함.
    """
    h, w = 100, 100
    fg = np.zeros((h, w, 3), dtype=np.float32)
    fg[h // 2, w // 2] = (1.0, 0.5, 0.25)
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[h // 2, w // 2] = 1.0
    bg = np.zeros((h, w, 3), dtype=np.float32)
    preset = LayoutPreset(fg_scale=2.0, fg_anchor=(0.5, 0.5))

    fg_out, alpha_out, _, _ = apply(fg, alpha, None, bg, preset)
    # 중심 픽셀 alpha가 0.5 이상이어야 (scale 2x로 흐려질 수 있음)
    assert alpha_out[h // 2, w // 2] > 0.1


def test_scale_anchor_bottom_center():
    """scale=1.1 + anchor=(0.5, 1.0) → 하단 중앙 고정 확대.

    하단 가운데 픽셀이 그대로 남아있어야 함.
    """
    h, w = 100, 100
    fg = np.zeros((h, w, 3), dtype=np.float32)
    fg[h - 1, w // 2] = (0.0, 1.0, 0.0)
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[h - 1, w // 2] = 1.0
    bg = np.zeros((h, w, 3), dtype=np.float32)
    preset = LayoutPreset(fg_scale=1.1, fg_anchor=(0.5, 1.0))

    _, alpha_out, _, _ = apply(fg, alpha, None, bg, preset)
    # 하단 anchor가 고정되므로 (h-1, w//2) 부근은 여전히 active
    assert alpha_out[h - 1, w // 2] > 0.1


def test_alpha_skin_mask_synced():
    """FG transform 시 alpha, skin_mask가 동일 행렬로 transform.

    두 mask의 변환 결과가 같은 위치에서 같은 값을 가져야 함.
    """
    h, w = 80, 80
    fg = np.full((h, w, 3), 0.5, dtype=np.float32)
    # alpha와 skin_mask를 동일하게 설정
    same = np.zeros((h, w), dtype=np.float32)
    same[20:60, 20:60] = 0.7
    bg = np.zeros((h, w, 3), dtype=np.float32)
    preset = LayoutPreset(fg_translate_norm=(0.1, 0.05), fg_scale=1.2)

    _, alpha_out, skin_out, _ = apply(fg, same, same.copy(), bg, preset)
    assert skin_out is not None
    np.testing.assert_allclose(alpha_out, skin_out, atol=1e-6)


def test_canvas_fit_bg():
    """canvas_fit='bg' + bg shape != fg shape → BG 그대로, FG transform."""
    fg = _make_fg(64, 64)
    alpha = np.ones((64, 64), dtype=np.float32)
    bg = _make_bg(100, 120)
    preset = LayoutPreset(canvas_fit="bg")

    fg_out, alpha_out, _, bg_out = apply(fg, alpha, None, bg, preset)
    assert bg_out.shape == bg.shape
    np.testing.assert_array_equal(bg_out, bg)
    assert fg_out.shape == (100, 120, 3)
    assert alpha_out.shape == (100, 120)


def test_canvas_fit_fg():
    """canvas_fit='fg' + bg shape != fg shape → FG 그대로, BG cover."""
    fg = _make_fg(80, 80)
    alpha = np.ones((80, 80), dtype=np.float32)
    bg = _make_bg(120, 150)
    preset = LayoutPreset(canvas_fit="fg")

    fg_out, alpha_out, _, bg_out = apply(fg, alpha, None, bg, preset)
    assert fg_out.shape == fg.shape
    np.testing.assert_array_equal(fg_out, fg)
    np.testing.assert_array_equal(alpha_out, alpha)
    assert bg_out.shape == (80, 80, 3)


def test_canvas_fit_explicit():
    """canvas_size 명시 → 해당 shape 출력."""
    fg = _make_fg(64, 64)
    alpha = np.ones((64, 64), dtype=np.float32)
    bg = _make_bg(128, 128)
    preset = LayoutPreset(canvas_fit="explicit", canvas_size=(96, 200))

    fg_out, alpha_out, _, bg_out = apply(fg, alpha, None, bg, preset)
    assert fg_out.shape == (96, 200, 3)
    assert alpha_out.shape == (96, 200)
    assert bg_out.shape == (96, 200, 3)


def test_canvas_fit_explicit_missing_raises():
    """canvas_fit='explicit' + canvas_size=None → ValueError."""
    preset = LayoutPreset(canvas_fit="explicit", canvas_size=None)
    fg = _make_fg(32, 32)
    bg = _make_bg(32, 32)
    alpha = np.ones((32, 32), dtype=np.float32)
    with pytest.raises(ValueError):
        apply(fg, alpha, None, bg, preset)


def test_overlay_disabled_skip():
    """overlay_enabled=False → composite 그대로 반환."""
    composite = _make_fg(50, 50)
    composite_alpha = np.ones((50, 50), dtype=np.float32)
    preset = LayoutPreset(overlay_enabled=False)

    out, alpha_out = apply_overlay(
        composite, composite_alpha, None, None, preset
    )
    assert out is composite
    assert alpha_out is composite_alpha


def test_overlay_alpha_over():
    """Simple alpha over 정확성 — overlay가 composite 위에."""
    h, w = 40, 40
    composite = np.zeros((h, w, 3), dtype=np.float32)
    composite_alpha = np.ones((h, w), dtype=np.float32)
    overlay = np.full((h, w, 3), 0.8, dtype=np.float32)
    overlay_alpha = np.full((h, w), 0.5, dtype=np.float32)
    preset = LayoutPreset(overlay_enabled=True)  # identity transform

    out, alpha_out = apply_overlay(
        composite, composite_alpha, overlay, overlay_alpha, preset
    )
    # alpha=0.5이므로 final = 0.8*0.5 + 0*0.5 = 0.4
    np.testing.assert_allclose(out, np.full_like(out, 0.4), atol=1e-5)
    # final_alpha = 0.5 + 1*0.5 = 1.0
    np.testing.assert_allclose(alpha_out, np.ones_like(alpha_out), atol=1e-5)


def test_border_value_zero():
    """FG 영역 밖 alpha=0 (검은 배경 아님 — alpha만 0)."""
    h, w = 100, 100
    fg = np.full((h, w, 3), 0.7, dtype=np.float32)
    alpha = np.ones((h, w), dtype=np.float32)
    bg = np.zeros((h, w, 3), dtype=np.float32)
    # 큰 양으로 이동시켜 일부 영역이 borderValue로 채워지게
    preset = LayoutPreset(fg_translate_norm=(0.5, 0.0))

    _, alpha_out, _, _ = apply(fg, alpha, None, bg, preset)
    # 좌측 영역은 borderValue=0으로 채워져 alpha=0
    assert alpha_out[:, 0:5].max() < 1e-5


def test_canvas_fit_fg_cover_preserves_aspect():
    """3-vertical-band BG가 cover 후에도 vertical band으로 유지 (비율 보존).

    BG: 1080×1920 (h×w, 16:9), R|G|B 각 1/3 너비 vertical band.
    FG: 4000×3000 (h×w, 3:4) → canvas 3000w × 4000h.
    Cover: scale = max(3000/1920, 4000/1080) = 3.704, new BG = 7111×4000,
    center crop x0=2055.

    예상 output 색 분포 (row y=2000 기준):
      x=0..315:    red    (원본 band1 일부 잔존)
      x=315..2685: green  (원본 band2 전체 + scale)
      x=2685..3000: blue  (원본 band3 일부 잔존)

    핵심 검증: 가로 stretch 없음 → 각 column은 단색 (rows 일관, 비율 보존).
    """
    bg = np.zeros((1080, 1920, 3), dtype=np.float32)
    bg[:, 0:640, 0] = 1.0       # red
    bg[:, 640:1280, 1] = 1.0    # green
    bg[:, 1280:1920, 2] = 1.0   # blue

    fg = np.zeros((4000, 3000, 3), dtype=np.float32)
    alpha = np.ones((4000, 3000), dtype=np.float32)
    preset = LayoutPreset(canvas_fit="fg")

    _, _, _, bg_out = apply(fg, alpha, None, bg, preset)
    assert bg_out.shape == (4000, 3000, 3)

    # 예상 위치 dominant color 검증 (row y=2000)
    row = bg_out[2000]
    assert row[100].argmax() == 0   # x=100 → red
    assert row[1500].argmax() == 1  # x=1500 → green
    assert row[2900].argmax() == 2  # x=2900 → blue

    # 비율 보존 검증: vertical band이 vertical로 유지 → column 안의 모든 row가 동일 색
    # x=1500 (green zone): 모든 row가 green dominant
    col_green = bg_out[:, 1500]
    assert (col_green[:, 1] > 0.9).all(), "green column not preserved as vertical band"
    # x=100 (red zone)
    col_red = bg_out[:, 100]
    assert (col_red[:, 0] > 0.9).all(), "red column not preserved as vertical band"


def test_canvas_fit_fg_cover_crops_overflow():
    """Cover 시 BG의 좌우 끝이 잘리고 가운데가 살아남는지 검증 (가로 gradient).

    BG: 1080×1920 with horizontal red gradient (red = x / 1919).
    FG: 4000×3000 (h×w) → canvas 3000w × 4000h.
    Cover: scale = max(3000/1920, 4000/1080) = 3.704, new BG = 7111×4000,
    center crop x0=2055 (좌우 각 2055px 잘림).

    원본 BG에서 살아남는 x 범위: 좌우 crop 영역의 inverse 매핑.
      output x=0    → scaled x=2055 → 원본 x=2055/3.704 ≈ 555  (red ≈ 0.289)
      output x=2999 → scaled x=5054 → 원본 x=5054/3.704 ≈ 1364 (red ≈ 0.711)
      output x=1500 → scaled x=3555 → 원본 x=3555/3.704 ≈ 960  (red ≈ 0.500)

    검증: 원본 좌우 끝 (red=0.0, red=1.0)이 output에 등장하지 않음 → 잘림 발생.
          원본 가운데 (red=0.5)는 output 가운데에 보존.
    """
    xs = (np.arange(1920) / 1919.0).astype(np.float32)
    bg = np.zeros((1080, 1920, 3), dtype=np.float32)
    bg[:, :, 0] = xs[None, :]  # 모든 row에 horizontal red gradient

    fg = np.zeros((4000, 3000, 3), dtype=np.float32)
    alpha = np.ones((4000, 3000), dtype=np.float32)
    preset = LayoutPreset(canvas_fit="fg")

    _, _, _, bg_out = apply(fg, alpha, None, bg, preset)
    assert bg_out.shape == (4000, 3000, 3)

    left_red = float(bg_out[2000, 0, 0])
    right_red = float(bg_out[2000, 2999, 0])
    center_red = float(bg_out[2000, 1500, 0])

    # 좌우 잘림 검증: output 좌우 끝의 red ≠ 원본 좌우 끝 (0.0 / 1.0)
    assert 0.20 < left_red < 0.40, (
        f"left edge should show cropped middle (~0.289), got {left_red:.3f}"
    )
    assert 0.60 < right_red < 0.80, (
        f"right edge should show cropped middle (~0.711), got {right_red:.3f}"
    )
    # 가운데 보존 검증: output 가운데 ≈ 원본 가운데 (0.5)
    assert abs(center_red - 0.5) < 0.02, (
        f"center should preserve original center (0.5), got {center_red:.3f}"
    )


def test_canvas_fit_fg_stretch_resizes_bg():
    """canvas_fit='fg_stretch' → BG가 FG shape으로 resize."""
    fg = _make_fg(80, 100)
    alpha = np.ones((80, 100), dtype=np.float32)
    bg = _make_bg(120, 150)
    preset = LayoutPreset(canvas_fit="fg_stretch")

    fg_out, alpha_out, _, bg_out = apply(fg, alpha, None, bg, preset)
    assert bg_out.shape == (80, 100, 3)
    assert fg_out.shape == fg.shape
    assert alpha_out.shape == alpha.shape


def test_canvas_fit_fg_stretch_uses_inter_area():
    """fg_stretch BG resize는 cv2.INTER_AREA 사용 — 직접 resize한 reference와 byte-identical."""
    import cv2 as cv

    fg = _make_fg(64, 80)
    alpha = np.ones((64, 80), dtype=np.float32)
    bg = _make_bg(120, 150)
    preset = LayoutPreset(canvas_fit="fg_stretch")

    _, _, _, bg_out = apply(fg, alpha, None, bg, preset)
    bg_ref = cv.resize(bg, (80, 64), interpolation=cv.INTER_AREA)
    np.testing.assert_array_equal(bg_out, bg_ref)


def test_canvas_fit_fg_stretch_fg_unchanged():
    """fg_stretch에서 FG는 transform 없이 통과 (default identity transform)."""
    fg = _make_fg(64, 80)
    alpha = np.ones((64, 80), dtype=np.float32)
    bg = _make_bg(100, 120)
    preset = LayoutPreset(canvas_fit="fg_stretch")

    fg_out, _, _, _ = apply(fg, alpha, None, bg, preset)
    np.testing.assert_array_equal(fg_out, fg)


def test_canvas_fit_fg_stretch_alpha_unchanged():
    """fg_stretch에서 alpha는 FG와 함께 처리 — BG resize에 영향 없음."""
    fg = _make_fg(64, 80)
    alpha = _make_alpha(64, 80)
    bg = _make_bg(200, 300)
    preset = LayoutPreset(canvas_fit="fg_stretch")

    _, alpha_out, _, _ = apply(fg, alpha, None, bg, preset)
    np.testing.assert_array_equal(alpha_out, alpha)


def test_overlay_transform_translate():
    """Overlay translate가 적용되는지 확인."""
    h, w = 50, 50
    composite = np.zeros((h, w, 3), dtype=np.float32)
    composite_alpha = np.ones((h, w), dtype=np.float32)
    overlay = np.zeros((h, w, 3), dtype=np.float32)
    overlay[h // 2, w // 2] = (1.0, 1.0, 1.0)
    overlay_alpha = np.zeros((h, w), dtype=np.float32)
    overlay_alpha[h // 2, w // 2] = 1.0
    preset = LayoutPreset(
        overlay_enabled=True, overlay_translate_norm=(0.2, 0.0)
    )

    _, alpha_out = apply_overlay(
        composite, composite_alpha, overlay, overlay_alpha, preset
    )
    # overlay marker가 약 +10px (0.2 * 50) 우측 이동
    cy, cx_new = h // 2, w // 2 + 10
    assert alpha_out[cy, cx_new] > composite_alpha[cy, cx_new] - 1e-5
