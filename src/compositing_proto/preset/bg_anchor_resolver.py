"""bg_anchor_resolver.py — BG anchor 결정.

라벨 우선, 없으면 fallback estimator. 결과를 BgAnchors로 반환.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from compositing_proto.core.anchor_match import BgAnchors
from compositing_proto.core.color_analysis import BgColorAnalysis
from compositing_proto.preset.anchor_preset import load_bg_preset
from compositing_proto.preset.fallback_estimators import (
    estimate_bg_diffuse_black,
    estimate_bg_diffuse_white,
)


def resolve_bg_anchors(
    bg_oklab: np.ndarray,
    bg_an: BgColorAnalysis,
    preset_path: Path | None = None,
) -> BgAnchors:
    """BG anchor 결정. 라벨 우선, 없으면 fallback estimator.

    부분 라벨 (white만 또는 black만) 지원: 라벨된 쪽은 라벨 사용, 다른 쪽은 fallback.

    Args:
        bg_oklab: H×W×3 Oklab BG.
        bg_an: BgColorAnalysis (cast, percentile).
        preset_path: BG preset JSON 경로. None이면 모두 fallback.

    Returns:
        BgAnchors. white_source/black_source는 "labeled" / "estimated"
        / "degenerate_fallback" 중 하나.
    """
    preset = load_bg_preset(preset_path) if preset_path is not None else None
    L = bg_oklab[..., 0]
    a = bg_oklab[..., 1]
    b = bg_oklab[..., 2]

    # White
    if preset is not None and preset.anchors.white is not None:
        L_white = preset.anchors.white.L
        white_a = preset.anchors.white.a
        white_b = preset.anchors.white.b
        white_source = "labeled"
    else:
        L_white, white_a, white_b = estimate_bg_diffuse_white(
            L, a, b,
            bg_cast_a=bg_an.cast_a,
            bg_cast_b=bg_an.cast_b,
            cast_confidence=bg_an.cast_confidence,
        )
        white_source = "estimated"

    # Black
    if preset is not None and preset.anchors.black is not None:
        L_black = preset.anchors.black.L
        black_source = "labeled"
    else:
        L_black, _, _ = estimate_bg_diffuse_black(L, a, b)
        black_source = "estimated"

    # Mid: 항상 percentile (라벨 시 활용은 향후)
    L_mid = bg_an.L_mid

    # Sanity: L_black < L_mid < L_white. 깨지면 percentile fallback.
    if not (L_black < L_mid < L_white):
        L_black = bg_an.L_black
        L_white = bg_an.L_white
        white_source = "degenerate_fallback"
        black_source = "degenerate_fallback"

    return BgAnchors(
        L_white=L_white,
        L_black=L_black,
        L_mid=L_mid,
        white_a=white_a,
        white_b=white_b,
        white_source=white_source,
        black_source=black_source,
    )
