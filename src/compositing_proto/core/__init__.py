"""compositing_proto.core — v1.6 Phase 7 합성 파이프라인 모듈.

Stage 1 (Color Match) + Stage 2 (Spatial Layout) + Stage 3 (Compositing).
Pre-Stage degrain + intra-stage defocus + post-processing은 외부 chain.
"""

from . import (
    anchor_match,
    cast_match,
    color_analysis,
    colorspace,
    compositor,
    defocus,
    degrain,
    edge_processing,
    layout,
)
from .compositor import (
    CompositePreset,
    CompositingInput,
    CompositingOutput,
    CompositingPipeline,
    DebugConfig,
)
from .defocus import DefocusPreset
from .degrain import DegrainPreset, GrainPlate
from .layout import LayoutPreset

__all__ = [
    # submodules
    "anchor_match",
    "cast_match",
    "color_analysis",
    "colorspace",
    "compositor",
    "defocus",
    "degrain",
    "edge_processing",
    "layout",
    # compositor public dataclass
    "CompositePreset",
    "CompositingInput",
    "CompositingOutput",
    "CompositingPipeline",
    "DebugConfig",
    # sub-preset / dataclass re-export
    "LayoutPreset",
    "DegrainPreset",
    "GrainPlate",
    "DefocusPreset",
]
