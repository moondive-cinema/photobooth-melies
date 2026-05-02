"""cast_resolver.py — cast_match 입력 결정 helper (Phase 2-A v2).

`CastMatchPreset.a/b`의 입력을 결정. v1까지는 `BgColorAnalysis.cast_a/b`
(image-wide mean)를 직접 사용했으나, 컬러풀한 BG에서는 image-wide mean이
*환경 cast*가 아닌 *BG의 색조 자체*를 반영해 인물 피부 hue가 BG 쪽으로
끌려가는 문제가 있었음.

v2는 환경 cast의 의미적 정의를 "광원이 디퓨즈 표면에 닿아 만든 색조 편향"으로
좁히고, **디퓨즈 화이트 위치의 (a, b)** 와 image-wide mean을 가중 결합.
화이트 위치는 라벨 우선, fallback은 cast-relative chromaticity gating
(estimate_bg_diffuse_white)으로 결정.
"""

from __future__ import annotations

from compositing_proto.core.anchor_match import BgAnchors
from compositing_proto.core.color_analysis import BgColorAnalysis


def derive_bg_cast_for_match(
    bg_anchors: BgAnchors,
    bg_an: BgColorAnalysis,
    weight_label: float = 0.7,
) -> tuple[float, float]:
    """cast_match 입력 (a, b) 결정.

    White anchor 위치의 (a, b)와 image-wide cast의 가중 결합. White anchor가
    라벨/estimator 어느 쪽이든 디퓨즈 화이트 위치의 측정값.

    Args:
        bg_anchors: resolve_bg_anchors() 결과. white_a, white_b 사용.
        bg_an: BgColorAnalysis. cast_a, cast_b 사용 (image-wide fallback).
        weight_label: 0~1. white anchor 가중치.
            0.0 = image-wide만 (v1과 동일 동작)
            1.0 = white anchor만
            0.7 = default (white anchor 신뢰 크게, image-wide는 보조).

    Returns:
        (cast_a, cast_b) — CastMatchPreset.a/b의 입력.
    """
    # degenerate_fallback: white_a/b가 신뢰할 만한 측정 아님 → image-wide로 자동 fallback
    if bg_anchors.white_source == "degenerate_fallback":
        return float(bg_an.cast_a), float(bg_an.cast_b)

    a = weight_label * bg_anchors.white_a + (1.0 - weight_label) * bg_an.cast_a
    b = weight_label * bg_anchors.white_b + (1.0 - weight_label) * bg_an.cast_b
    return float(a), float(b)
