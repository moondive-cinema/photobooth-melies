"""two_stage_matter.py — 2-stage 매팅 통합 인터페이스 (v2.0)

BiRefNet (coarse) → trimap (auto) → ViTMatte (fine)의 표준 워크플로.

Architecture:
    Stage 1: BiRefNet HR-matting  → coarse alpha (semantic 우수)
    Stage 2: erode/dilate         → automatic trimap
    Stage 3: ViTMatte (small)     → fine alpha (boundary 우수)

이 클래스는 매팅 v2.0의 외부 노출 인터페이스. 직접 인스턴스화하여 사용.
v1.x BiRefNetMatter 단독 호출은 birefnet_matting.py에서 그대로 가능.

성능 (M1 MacBook 8GB, MPS, 1024×1024):
    BiRefNet 추론:    ~6-8초
    Trimap 생성:      ~0.3초
    ViTMatte 추론:    ~1초
    Total (캐시 후):  ~10-13초
    Total (첫 로드):  ~16-25초

사용:
    from compositing_proto.matting.two_stage_matter import TwoStageMatter
    matter = TwoStageMatter(device="auto")
    alpha = matter.extract(image_rgb)

v2.0 — 초기 구현
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .birefnet_matting import BiRefNetMatter
from .trimap_generation import generate_trimap, trimap_statistics
from .vitmatte_matting import ViTMatteRefiner


@dataclass
class TwoStageConfig:
    """TwoStageMatter 동작 파라미터.

    BiRefNet 단계:
        birefnet_resolution: 1024 (M1 8GB 제약)
        birefnet_model_id: ZhengPeng7/BiRefNet_HR-matting (v1.1 default)

    Trimap 단계:
        erode_inner: 20 (definite-FG 영역 안쪽 침식)
        erode_outer: 40 (definite-BG 영역 침식 → unknown 띠 확장)
        erode_kernel: 3 (3x3 ellipse)
        binary_threshold: 0.5

    ViTMatte 단계:
        vitmatte_resolution: 1024
        vitmatte_model_id: hustvl/vitmatte-small-composition-1k
        alpha_gamma: 1.5 (VFX 표준 strict, sRGB 단순 합성 sweet spot)
    """

    # BiRefNet
    birefnet_resolution: int = 1024
    birefnet_model_id: str = BiRefNetMatter.MODEL_ID_DEFAULT

    # Trimap
    erode_inner: int = 20
    erode_outer: int = 40
    erode_kernel: int = 3
    binary_threshold: float = 0.5

    # ViTMatte
    vitmatte_resolution: int = 1024
    vitmatte_model_id: str = ViTMatteRefiner.MODEL_ID_DEFAULT
    alpha_gamma: float = 1.5


class TwoStageMatter:
    """2-stage trimap-guided 매팅.

    BiRefNet으로 coarse alpha 추출 → 자동 trimap 생성 → ViTMatte로 정밀화.

    Args:
        device: "auto" / "cuda" / "mps" / "cpu"
        config: TwoStageConfig (None이면 default)
        keep_loaded: True면 두 모델 동시 로드 (반복 호출 시 빠름, 메모리 부담).
            False면 BiRefNet 추론 후 unload, ViTMatte 로드 (M1 8GB default).
    """

    def __init__(
        self,
        device: str = "auto",
        config: Optional[TwoStageConfig] = None,
        keep_loaded: bool = False,
    ):
        if not TORCH_AVAILABLE:
            raise RuntimeError("torch required for TwoStageMatter")

        self.device_arg = device
        self.config = config or TwoStageConfig()
        self.keep_loaded = keep_loaded

        # Lazy init
        self._birefnet: Optional[BiRefNetMatter] = None
        self._vitmatte: Optional[ViTMatteRefiner] = None

    def _get_birefnet(self) -> BiRefNetMatter:
        if self._birefnet is None:
            self._birefnet = BiRefNetMatter(
                device=self.device_arg,
                resolution=self.config.birefnet_resolution,
                model_id=self.config.birefnet_model_id,
            )
        return self._birefnet

    def _get_vitmatte(self) -> ViTMatteRefiner:
        if self._vitmatte is None:
            self._vitmatte = ViTMatteRefiner(
                device=self.device_arg,
                resolution=self.config.vitmatte_resolution,
                model_id=self.config.vitmatte_model_id,
                alpha_gamma=self.config.alpha_gamma,
            )
        return self._vitmatte

    def _release_birefnet(self):
        if self._birefnet is not None:
            del self._birefnet
            self._birefnet = None
            self._gc()

    def _release_vitmatte(self):
        if self._vitmatte is not None:
            del self._vitmatte
            self._vitmatte = None
            self._gc()

    @staticmethod
    def _gc():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def extract(
        self,
        image: np.ndarray,
        return_intermediates: bool = False,
    ) -> np.ndarray | dict:
        """2-stage 매팅 실행.

        Args:
            image: HxWx3 uint8 또는 float32 [0,1] RGB
            return_intermediates: True면 dict로 모든 단계 결과 반환

        Returns:
            return_intermediates=False (default):
                alpha: HxW float32 [0,1]
            return_intermediates=True:
                {
                    "alpha": HxW float32 [0,1] (final, ViTMatte + gamma 적용),
                    "coarse_alpha": HxW float32 [0,1] (BiRefNet 출력),
                    "trimap": HxW uint8 (0/128/255),
                    "trimap_stats": dict (trimap_statistics 결과),
                    "timings": dict (각 단계 소요 시간 초),
                }
        """
        timings = {}

        # Stage 1: BiRefNet coarse alpha
        t0 = time.time()
        birefnet = self._get_birefnet()
        coarse_alpha = birefnet.extract(image)
        timings["birefnet_infer"] = time.time() - t0

        if not self.keep_loaded:
            self._release_birefnet()

        # Stage 2: Auto trimap
        t0 = time.time()
        trimap = generate_trimap(
            coarse_alpha,
            erode_inner=self.config.erode_inner,
            erode_outer=self.config.erode_outer,
            kernel_size=self.config.erode_kernel,
            threshold=self.config.binary_threshold,
        )
        timings["trimap_gen"] = time.time() - t0
        stats = trimap_statistics(trimap)

        # Stage 3: ViTMatte fine alpha
        t0 = time.time()
        vitmatte = self._get_vitmatte()
        fine_alpha = vitmatte.refine(image, trimap)
        timings["vitmatte_infer"] = time.time() - t0

        if not self.keep_loaded:
            self._release_vitmatte()

        timings["total"] = sum(timings.values())

        if return_intermediates:
            return {
                "alpha": fine_alpha,
                "coarse_alpha": coarse_alpha,
                "trimap": trimap,
                "trimap_stats": stats,
                "timings": timings,
            }

        return fine_alpha

    def release(self):
        """명시적 모델 unload (장기간 호출 안 할 때)."""
        self._release_birefnet()
        self._release_vitmatte()

    def __repr__(self):
        return (
            f"TwoStageMatter(device={self.device_arg}, "
            f"birefnet_res={self.config.birefnet_resolution}, "
            f"vitmatte_res={self.config.vitmatte_resolution}, "
            f"alpha_gamma={self.config.alpha_gamma})"
        )
