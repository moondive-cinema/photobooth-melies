"""trimap_generation.py — coarse alpha → trimap 자동 변환

ViTMatte 등 trimap-guided 매팅 모델 입력용 trimap 생성.
표준 패턴: erode(binary_mask), erode(1-binary_mask)로 definite-FG/BG 영역 분리.

이 모듈은 학습 모델 호출 없음 — 순수 OpenCV morphology.

v1.0 — 초기 구현 (matting v2.0 동반)
"""

from __future__ import annotations

import cv2
import numpy as np


def generate_trimap(
    alpha: np.ndarray,
    erode_inner: int = 20,
    erode_outer: int = 40,
    kernel_size: int = 3,
    threshold: float = 0.5,
) -> np.ndarray:
    """Coarse alpha에서 trimap 생성.

    Args:
        alpha: HxW float32 [0,1] coarse alpha
        erode_inner: definite-FG 영역 erosion iterations
            (값이 클수록 unknown 띠가 인물 안쪽으로 더 들어감)
        erode_outer: definite-BG 영역 erosion iterations
            (값이 클수록 unknown 띠가 BG 쪽으로 더 넓어짐)
        kernel_size: morphology kernel size (odd integer)
        threshold: binary mask 변환 임계값

    Returns:
        trimap: HxW uint8 (0=BG, 128=unknown, 255=FG)
    """
    if alpha.dtype != np.float32:
        alpha = alpha.astype(np.float32)

    binary = (alpha > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    fg_certain = cv2.erode(binary, kernel, iterations=erode_inner)
    bg_certain = cv2.erode(1 - binary, kernel, iterations=erode_outer)

    trimap = np.full_like(binary, 128, dtype=np.uint8)
    trimap[bg_certain == 1] = 0
    trimap[fg_certain == 1] = 255

    return trimap


def trimap_statistics(trimap: np.ndarray) -> dict:
    """디버깅/리포팅용 trimap 통계.

    Returns:
        dict with keys: fg_pixels, bg_pixels, unknown_pixels,
                       fg_ratio, bg_ratio, unknown_ratio
    """
    total = trimap.size
    fg = int((trimap == 255).sum())
    bg = int((trimap == 0).sum())
    unknown = total - fg - bg
    return {
        "fg_pixels": fg,
        "bg_pixels": bg,
        "unknown_pixels": unknown,
        "fg_ratio": fg / total,
        "bg_ratio": bg / total,
        "unknown_ratio": unknown / total,
    }
