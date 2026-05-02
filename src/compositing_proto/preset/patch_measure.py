"""patch_measure.py — BG anchor 라벨링용 robust patch 측정.

라벨링 앱과 런타임이 공유하는 single source of truth. MAD-robust median으로
패치 내 작은 specular/dust 영향 회피.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from compositing_proto.preset.anchor_preset import AnchorPatch


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatchMeasurement:
    """단일 patch의 측정 결과."""

    L: float
    C: float
    a: float
    b: float
    L_std: float
    inlier_ratio: float
    pixel_count: int


# ---------------------------------------------------------------------------
# ROI extraction
# ---------------------------------------------------------------------------


def _extract_circle_roi(
    image_oklab: np.ndarray, x: int, y: int, r: int
) -> np.ndarray:
    """원형 마스크 적용 후 (N, 3) 형태로 반환. 이미지 경계 밖은 자동 클립."""
    H, W = image_oklab.shape[:2]
    if r <= 0:
        return np.empty((0, 3), dtype=image_oklab.dtype)

    x0 = max(0, x - r)
    x1 = min(W, x + r + 1)
    y0 = max(0, y - r)
    y1 = min(H, y + r + 1)
    if x0 >= x1 or y0 >= y1:
        return np.empty((0, 3), dtype=image_oklab.dtype)

    sub = image_oklab[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    return sub[mask]


def _extract_box_roi(
    image_oklab: np.ndarray, x: int, y: int, w: int, h: int
) -> np.ndarray:
    """직사각 ROI를 (N, 3) 형태로 반환. 이미지 경계 밖은 자동 클립."""
    H, W = image_oklab.shape[:2]
    if w <= 0 or h <= 0:
        return np.empty((0, 3), dtype=image_oklab.dtype)

    x0 = max(0, x)
    x1 = min(W, x + w)
    y0 = max(0, y)
    y1 = min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return np.empty((0, 3), dtype=image_oklab.dtype)

    sub = image_oklab[y0:y1, x0:x1]
    return sub.reshape(-1, 3)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def measure_patch(
    image_oklab: np.ndarray,
    patch: AnchorPatch,
) -> PatchMeasurement:
    """단일 patch의 robust 측정.

    MAD (Median Absolute Deviation) 기반 outlier rejection으로 패치 내 작은
    specular/dust 영향 회피. degenerate 케이스 (MAD=0, 패치 비어있음)는
    fallback으로 안전 처리.
    """
    if patch.type == "circle":
        if patch.r is None:
            raise ValueError("circle patch missing 'r'")
        roi = _extract_circle_roi(image_oklab, patch.x, patch.y, patch.r)
    elif patch.type == "box":
        if patch.w is None or patch.h is None:
            raise ValueError("box patch missing 'w' or 'h'")
        roi = _extract_box_roi(image_oklab, patch.x, patch.y, patch.w, patch.h)
    else:
        raise ValueError(f"unknown patch type: {patch.type!r}")

    if roi.size == 0:
        return PatchMeasurement(
            L=0.0, C=0.0, a=0.0, b=0.0,
            L_std=0.0, inlier_ratio=0.0, pixel_count=0,
        )

    L = roi[..., 0].astype(np.float64).flatten()
    a = roi[..., 1].astype(np.float64).flatten()
    b = roi[..., 2].astype(np.float64).flatten()

    L_med = float(np.median(L))
    L_mad = float(np.median(np.abs(L - L_med)))

    if L_mad > 0.0:
        threshold = 3.0 * 1.4826 * L_mad
        inlier = np.abs(L - L_med) < threshold
        if not inlier.any():
            inlier = np.ones_like(L, dtype=bool)
    else:
        inlier = np.ones_like(L, dtype=bool)

    L_in = L[inlier]
    a_in = a[inlier]
    b_in = b[inlier]
    C = np.sqrt(a_in ** 2 + b_in ** 2)

    return PatchMeasurement(
        L=float(np.median(L_in)),
        C=float(np.median(C)),
        a=float(np.median(a_in)),
        b=float(np.median(b_in)),
        L_std=float(np.std(L_in)),
        inlier_ratio=float(inlier.mean()),
        pixel_count=int(L.size),
    )


def aggregate_patches(
    measurements: list[PatchMeasurement],
) -> dict[str, float]:
    """다중 patch 측정 → AnchorEntry의 통계 필드.

    Cross-patch L 일관성 (`L_std_across_patches`)으로 anchor 단위 검증 가능.

    Returns:
        dict with keys: L, C, a, b, L_std_across_patches.
    """
    if not measurements:
        return {"L": 0.0, "C": 0.0, "a": 0.0, "b": 0.0, "L_std_across_patches": 0.0}

    Ls = np.array([m.L for m in measurements], dtype=np.float64)
    Cs = np.array([m.C for m in measurements], dtype=np.float64)
    As = np.array([m.a for m in measurements], dtype=np.float64)
    Bs = np.array([m.b for m in measurements], dtype=np.float64)

    return {
        "L": float(np.mean(Ls)),
        "C": float(np.mean(Cs)),
        "a": float(np.mean(As)),
        "b": float(np.mean(Bs)),
        "L_std_across_patches": float(np.std(Ls)),
    }
