"""vitmatte_matting.py — ViTMatte 정밀 매팅

trimap-guided 매팅 모델. coarse alpha (binary mask)와 trimap을 입력으로
외곽 정밀도 우수한 fine alpha 출력.

요구사항:
    transformers >= 5.0
    모델: hustvl/vitmatte-small-composition-1k (HuggingFace, MIT)

성능 (M1 MacBook 8GB, MPS, 1024 inference):
    추론: ~1초 (모델 로드 후)
    로드: ~1-3초 (캐시된 후)

사용:
    from vitmatte_matting import ViTMatteRefiner
    refiner = ViTMatteRefiner(device="auto", resolution=1024)
    fine_alpha = refiner.refine(image_rgb_uint8, trimap_uint8)

v1.0 — 초기 구현 (matting v2.0 동반, experiment_vitmatte.py에서 검증된 로직 이식)
"""

from __future__ import annotations

import time

import cv2
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


class ViTMatteRefiner:
    """ViTMatte trimap-guided 매팅 wrapper.

    Args:
        device: "auto" / "cuda" / "mps" / "cpu"
        resolution: 추론 시 긴 변 기준 리사이즈 해상도. 기본 1024.
            (M1 MacBook 8GB RAM 제약. GPU 환경에서는 더 큰 값도 가능.)
        model_id: HuggingFace 모델 ID
        alpha_gamma: 출력 alpha에 적용할 gamma (1.0=비활성)
            VFX 표준 stricter 효과. 1.5가 sRGB 단순 합성 환경에서 sweet spot.
            v1.6 파이프라인 통합 시 재검증 필요.
    """

    MODEL_ID_DEFAULT = "hustvl/vitmatte-small-composition-1k"

    def __init__(
        self,
        device: str = "auto",
        resolution: int = 1024,
        model_id: str = MODEL_ID_DEFAULT,
        alpha_gamma: float = 1.5,
    ):
        if not TORCH_AVAILABLE or not HF_AVAILABLE:
            raise RuntimeError(
                "ViTMatte requires torch + transformers (>=5.0). "
                "Install: pip install torch transformers"
            )

        # 디바이스 결정 — BiRefNetMatter와 동일 패턴
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.resolution = resolution
        self.alpha_gamma = alpha_gamma
        self.model_id = model_id

        print(f"Loading ViTMatte from {model_id}...")
        t0 = time.time()
        self.processor = VitMatteImageProcessor.from_pretrained(model_id)
        self.model = VitMatteForImageMatting.from_pretrained(model_id).to(self.device).eval()
        print(f"ViTMatte loaded in {time.time()-t0:.1f}s "
              f"(device={self.device}, res={resolution}, gamma={alpha_gamma})")

    @torch.no_grad()
    def refine(
        self,
        image: np.ndarray,
        trimap: np.ndarray,
    ) -> np.ndarray:
        """이미지 + trimap에서 정밀 alpha 추출.

        Args:
            image: HxWx3 uint8 또는 float32 [0,1] RGB
            trimap: HxW uint8 (0=BG, 128=unknown, 255=FG)

        Returns:
            alpha: HxW float32 [0,1]
        """
        from PIL import Image as PILImage

        orig_h, orig_w = image.shape[:2]

        # uint8 변환
        if image.dtype in (np.float32, np.float64):
            img_u8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        else:
            img_u8 = image

        # 긴 변 기준 리사이즈
        scale = self.resolution / max(orig_h, orig_w)
        if scale < 1.0:
            inf_h, inf_w = int(orig_h * scale), int(orig_w * scale)
        else:
            inf_h, inf_w = orig_h, orig_w

        pil_image = PILImage.fromarray(img_u8)
        pil_trimap = PILImage.fromarray(trimap, mode="L")

        if scale < 1.0:
            pil_image_inf = pil_image.resize((inf_w, inf_h), PILImage.BILINEAR)
            pil_trimap_inf = pil_trimap.resize((inf_w, inf_h), PILImage.NEAREST)
        else:
            pil_image_inf = pil_image
            pil_trimap_inf = pil_trimap

        # Processor + 추론
        inputs = self.processor(
            images=pil_image_inf,
            trimaps=pil_trimap_inf,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        t0 = time.time()
        try:
            outputs = self.model(**inputs)
        except RuntimeError as e:
            # MPS 미지원 op 발생 시 CPU 폴백
            if self.device.type == "mps":
                print(f"  ⚠️ ViTMatte MPS inference failed ({e}), falling back to CPU")
                self.model = self.model.to("cpu")
                self.device = torch.device("cpu")
                inputs = {k: v.to("cpu") for k, v in inputs.items()}
                outputs = self.model(**inputs)
            else:
                raise

        # outputs.alphas attribute 검증 (transformers 버전 호환)
        if not hasattr(outputs, "alphas"):
            available = [k for k in dir(outputs) if not k.startswith("_")]
            raise RuntimeError(
                f"ViTMatte output missing 'alphas' attribute. "
                f"Available: {available}. transformers version mismatch likely."
            )

        alpha_padded = outputs.alphas[0, 0].cpu().float().numpy()
        elapsed = time.time() - t0

        # CRITICAL: ViTMatteImageProcessor가 size_divisibility=32로 bottom-right padding.
        # 원본 비율 복원 전에 padding 영역 슬라이스 제거.
        # (experiment_vitmatte.py에서 검증된 패치 — 누락 시 매트가 시프트됨)
        alpha = alpha_padded[:inf_h, :inf_w]

        # 원본 해상도로 복원
        if alpha.shape != (orig_h, orig_w):
            alpha = cv2.resize(alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # alpha_gamma 적용 (VFX 표준 stricter 효과)
        if self.alpha_gamma != 1.0:
            alpha = np.power(np.clip(alpha, 0.0, 1.0), self.alpha_gamma)

        alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)

        print(f"  ViTMatte refine: {orig_w}×{orig_h} → {self.resolution}² "
              f"→ {elapsed:.3f}s ({self.device}, gamma={self.alpha_gamma})")

        return alpha
