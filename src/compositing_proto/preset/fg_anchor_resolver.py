"""fg_anchor_resolver.py — FG anchor 결정.

Phase 2-A v4: FgColorAnalysis percentile만 사용. 향후 (별도 spec)
FG 라벨링 또는 facial landmark (MediaPipe FaceMesh) 추가.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from compositing_proto.core.anchor_match import FgAnchors
from compositing_proto.core.color_analysis import FgColorAnalysis


def resolve_fg_anchors(
    fg_an: FgColorAnalysis,
    preset_path: Path | None = None,        # 향후: FG 라벨링
    fg_image: np.ndarray | None = None,     # 향후: FaceMesh 자동 추출
    alpha: np.ndarray | None = None,        # 향후: matting region 제한용
) -> FgAnchors:
    """FG anchor 결정.

    현재: percentile-only (FgColorAnalysis 그대로 변환).
    향후 확장 (별도 spec):
    - preset_path 제공 시 라벨된 patch에서 anchor
    - fg_image + alpha 제공 시 MediaPipe FaceMesh로 sclera/nostril 추출

    Args:
        fg_an: FgColorAnalysis (5-point percentile).
        preset_path: 향후 FG 라벨 path (현재 무시).
        fg_image: 향후 FaceMesh 입력 (현재 무시).
        alpha: 향후 ROI 제한 (현재 무시).

    Returns:
        FgAnchors with source="percentile".
    """
    # TODO (별도 spec): 라벨 path
    # TODO (별도 spec): FaceMesh path
    return FgAnchors(
        L_white=fg_an.L_white,
        L_black=fg_an.L_black,
        L_mid=fg_an.L_mid,
        source="percentile",
    )
