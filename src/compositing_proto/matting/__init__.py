"""compositing_proto.matting — 매팅 모듈

v1.x: BiRefNet 단독 매팅
    from compositing_proto.matting import BiRefNetMatter

v2.0: 2-stage trimap-guided 매팅 (default)
    from compositing_proto.matting import TwoStageMatter
"""

from .birefnet_matting import BiRefNetMatter
from .trimap_generation import generate_trimap, trimap_statistics
from .two_stage_matter import TwoStageConfig, TwoStageMatter
from .vitmatte_matting import ViTMatteRefiner

__all__ = [
    "BiRefNetMatter",
    "ViTMatteRefiner",
    "TwoStageMatter",
    "TwoStageConfig",
    "generate_trimap",
    "trimap_statistics",
]
