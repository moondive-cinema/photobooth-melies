"""patch_measure unit tests.

ROI 추출 (circle/box, 경계 클립), MAD outlier rejection, aggregate 통계.
"""

import numpy as np
import pytest

from compositing_proto.preset.anchor_preset import AnchorPatch
from compositing_proto.preset.patch_measure import (
    PatchMeasurement,
    _extract_box_roi,
    _extract_circle_roi,
    aggregate_patches,
    measure_patch,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _flat_image(L: float = 0.5, a: float = 0.0, b: float = 0.0,
                shape: tuple[int, int] = (200, 200)) -> np.ndarray:
    img = np.zeros((*shape, 3), dtype=np.float32)
    img[..., 0] = L
    img[..., 1] = a
    img[..., 2] = b
    return img


# ---------------------------------------------------------------------------
# ROI extraction
# ---------------------------------------------------------------------------


def test_extract_circle_roi_basic():
    img = _flat_image(L=0.5)
    roi = _extract_circle_roi(img, x=100, y=100, r=10)
    # π·r² 근사 (정수 격자)
    assert 280 < roi.shape[0] < 360
    assert roi.shape[1] == 3
    assert np.allclose(roi[..., 0], 0.5)


def test_extract_circle_roi_clips_at_image_edge():
    img = _flat_image(L=0.5, shape=(100, 100))
    roi = _extract_circle_roi(img, x=5, y=5, r=20)
    assert roi.shape[0] > 0
    # 이미지 밖 픽셀은 포함 안 됨 (clip)
    assert np.allclose(roi[..., 0], 0.5)


def test_extract_circle_roi_zero_radius():
    img = _flat_image()
    roi = _extract_circle_roi(img, x=50, y=50, r=0)
    assert roi.shape == (0, 3)


def test_extract_circle_roi_outside_image():
    img = _flat_image(shape=(100, 100))
    roi = _extract_circle_roi(img, x=200, y=200, r=10)
    assert roi.shape == (0, 3)


def test_extract_box_roi_basic():
    img = _flat_image(L=0.5)
    roi = _extract_box_roi(img, x=10, y=20, w=30, h=40)
    assert roi.shape == (40 * 30, 3)
    assert np.allclose(roi[..., 0], 0.5)


def test_extract_box_roi_clips_at_image_edge():
    img = _flat_image(L=0.5, shape=(50, 50))
    roi = _extract_box_roi(img, x=40, y=40, w=20, h=20)
    # 40~50 영역만 살아남음 → 10x10
    assert roi.shape == (100, 3)


def test_extract_box_roi_zero_size():
    img = _flat_image()
    roi = _extract_box_roi(img, x=10, y=10, w=0, h=10)
    assert roi.shape == (0, 3)


# ---------------------------------------------------------------------------
# measure_patch
# ---------------------------------------------------------------------------


def test_measure_patch_circle_flat():
    img = _flat_image(L=0.7, a=0.01, b=-0.02)
    patch = AnchorPatch(type="circle", x=100, y=100, r=15)
    m = measure_patch(img, patch)
    assert isinstance(m, PatchMeasurement)
    assert abs(m.L - 0.7) < 1e-5
    assert abs(m.a - 0.01) < 1e-5
    assert abs(m.b - (-0.02)) < 1e-5
    assert m.L_std < 1e-5
    assert m.inlier_ratio == 1.0
    assert m.pixel_count > 0


def test_measure_patch_box_flat():
    img = _flat_image(L=0.3)
    patch = AnchorPatch(type="box", x=50, y=50, w=20, h=30)
    m = measure_patch(img, patch)
    assert abs(m.L - 0.3) < 1e-5
    assert m.pixel_count == 600


def test_measure_patch_rejects_outliers_via_mad():
    """소수 specular 픽셀이 median에 영향 안 줌 (현실적인 noisy 표면 + 외부 outlier)."""
    rng = np.random.default_rng(42)
    img = np.zeros((50, 50, 3), dtype=np.float32)
    img[..., 0] = 0.5 + rng.normal(0, 0.005, size=(50, 50)).astype(np.float32)
    # 작은 specular 영역 (5x5)
    img[20:25, 20:25, 0] = 0.99
    patch = AnchorPatch(type="box", x=10, y=10, w=30, h=30)
    m = measure_patch(img, patch)
    # median은 specular 무시 (noisy 표면 위주)
    assert abs(m.L - 0.5) < 0.005
    # inlier_ratio 1보다 작음 (outlier 25 픽셀)
    assert m.inlier_ratio < 1.0


def test_measure_patch_degenerate_zero_mad():
    """완전 평탄 (MAD=0) → inlier 전체로 fallback."""
    img = _flat_image(L=0.5)
    patch = AnchorPatch(type="circle", x=50, y=50, r=10)
    m = measure_patch(img, patch)
    assert m.inlier_ratio == 1.0
    assert abs(m.L - 0.5) < 1e-5


def test_measure_patch_outside_image_returns_zeros():
    img = _flat_image(shape=(100, 100))
    patch = AnchorPatch(type="circle", x=500, y=500, r=10)
    m = measure_patch(img, patch)
    assert m.pixel_count == 0
    assert m.L == 0.0
    assert m.inlier_ratio == 0.0


def test_measure_patch_rejects_unknown_type():
    img = _flat_image()
    patch = AnchorPatch(type="hexagon", x=10, y=10)
    with pytest.raises(ValueError, match="patch type"):
        measure_patch(img, patch)


def test_measure_patch_chroma_value():
    """C = sqrt(a² + b²)."""
    img = _flat_image(L=0.5, a=0.03, b=0.04)
    patch = AnchorPatch(type="circle", x=100, y=100, r=10)
    m = measure_patch(img, patch)
    assert abs(m.C - 0.05) < 1e-5


# ---------------------------------------------------------------------------
# aggregate_patches
# ---------------------------------------------------------------------------


def test_aggregate_empty():
    result = aggregate_patches([])
    assert result == {"L": 0.0, "C": 0.0, "a": 0.0, "b": 0.0, "L_std_across_patches": 0.0}


def test_aggregate_single_patch():
    m = PatchMeasurement(L=0.85, C=0.012, a=-0.003, b=0.011,
                          L_std=0.018, inlier_ratio=0.95, pixel_count=1000)
    result = aggregate_patches([m])
    assert result["L"] == 0.85
    assert result["L_std_across_patches"] == 0.0  # 단일 → 분산 없음


def test_aggregate_multi_patch_l_std():
    """여러 patch의 L 분산 = L_std_across_patches."""
    measurements = [
        PatchMeasurement(L=0.80, C=0.01, a=0.0, b=0.0, L_std=0.0, inlier_ratio=1.0, pixel_count=100),
        PatchMeasurement(L=0.84, C=0.01, a=0.0, b=0.0, L_std=0.0, inlier_ratio=1.0, pixel_count=100),
        PatchMeasurement(L=0.88, C=0.01, a=0.0, b=0.0, L_std=0.0, inlier_ratio=1.0, pixel_count=100),
    ]
    result = aggregate_patches(measurements)
    assert abs(result["L"] - 0.84) < 1e-6
    # std of [0.80, 0.84, 0.88] ≈ 0.0327
    assert abs(result["L_std_across_patches"] - np.std([0.80, 0.84, 0.88])) < 1e-6
