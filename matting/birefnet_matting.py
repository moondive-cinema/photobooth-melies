"""
birefnet_matting.py — BiRefNet-HR 기반 알파 매트 추출

포토부스 파이프라인의 매팅 단계.
BiRefNet-HR-matting 모델을 사용하여 고해상도 알파 마스크를 생성.

요구사항:
    pip install torch torchvision transformers
    모델: ZhengPeng7/BiRefNet (HuggingFace, MIT License)

사용:
    from birefnet_matting import BiRefNetMatter

    matter = BiRefNetMatter(device="cuda", resolution=2048)
    alpha = matter.extract(image_rgb)   # HxW float32 [0,1]
    alpha = matter.extract_from_file("portrait.png")

성능 (RTX 4070 Ti Super, FP16):
    1024×1024: ~0.3s
    2048×2048: ~1.2s

v1.0 — 초기 구현
"""

from __future__ import annotations
import time
from pathlib import Path
from typing import Optional, Literal

import numpy as np
import cv2

try:
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    # Stub for when torch is not available (module still importable)
    class _torch_stub:
        @staticmethod
        def no_grad():
            def decorator(fn):
                return fn
            return decorator
    torch = _torch_stub()
    print("⚠️  torch not available. BiRefNet matting disabled.")

try:
    from transformers import AutoModelForImageSegmentation
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("⚠️  transformers not available. BiRefNet matting disabled.")


# ── BiRefNet Matter ──────────────────────────────────────────────────────────

class BiRefNetMatter:
    """BiRefNet-HR 기반 알파 매트 추출기.

    Args:
        device: "cuda" | "cpu" | "auto"
        resolution: 추론 해상도 (정사각형). 1024 또는 2048 권장.
            높을수록 디테일 좋지만 VRAM/시간 증가.
        model_id: HuggingFace 모델 ID.
        fp16: FP16 추론 사용 여부 (CUDA에서만 적용).
    """

    MODEL_ID_DEFAULT = "ZhengPeng7/BiRefNet"

    def __init__(
        self,
        device: str = "auto",
        resolution: int = 2048,
        model_id: str = MODEL_ID_DEFAULT,
        fp16: bool = True,
    ):
        if not TORCH_AVAILABLE or not HF_AVAILABLE:
            raise RuntimeError(
                "BiRefNet requires torch + transformers. "
                "Install: pip install torch torchvision transformers"
            )

        # 디바이스 결정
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
        # FP16: CUDA에서만. MPS는 일부 op에서 float16 미지원 이슈 있음
        self.fp16 = fp16 and self.device.type == "cuda"
        self.dtype = torch.float16 if self.fp16 else torch.float32

        print(f"Loading BiRefNet from {model_id}...")
        t0 = time.time()

        self.model = AutoModelForImageSegmentation.from_pretrained(
            model_id,
            trust_remote_code=True,
        )
        self.model.to(self.device, dtype=self.dtype)
        self.model.eval()

        # 전처리 transform
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        print(f"BiRefNet loaded in {time.time()-t0:.1f}s "
              f"(device={self.device}, fp16={self.fp16}, res={resolution})")

    @torch.no_grad()
    def extract(
        self,
        image: np.ndarray,
        threshold: float = 0.5,
        refine: bool = True,
    ) -> np.ndarray:
        """RGB 이미지에서 알파 매트 추출.

        Args:
            image: HxWx3 uint8 또는 float32 [0,1] RGB
            threshold: 이진화 임계값 (0=soft matte, >0=hard edge)
                0.0이면 soft matte 그대로 반환
            refine: 후처리 (morphological cleanup) 적용 여부

        Returns:
            alpha: HxW float32 [0,1]
        """
        orig_h, orig_w = image.shape[:2]

        # uint8로 변환 (PIL 호환)
        if image.dtype == np.float32 or image.dtype == np.float64:
            img_u8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        else:
            img_u8 = image

        # 리사이즈 → 정사각형 (패딩 + 리사이즈)
        img_resized = _resize_pad_square(img_u8, self.resolution)

        # Transform → tensor
        tensor = self.transform(img_resized).unsqueeze(0)  # 1xCxHxW
        tensor = tensor.to(self.device, dtype=self.dtype)

        # 추론
        t0 = time.time()
        try:
            outputs = self.model(tensor)
        except RuntimeError as e:
            # MPS에서 미지원 연산 발생 시 CPU 폴백
            if self.device.type == "mps":
                print(f"  ⚠️ MPS inference failed ({e}), falling back to CPU")
                self.device = torch.device("cpu")
                self.model = self.model.to(self.device)
                tensor = tensor.to(self.device, dtype=torch.float32)
                self.dtype = torch.float32
                self.fp16 = False
                outputs = self.model(tensor)
            else:
                raise

        # BiRefNet 출력: 마지막 레이어의 sigmoid 결과
        if isinstance(outputs, (list, tuple)):
            pred = outputs[-1]
        else:
            pred = outputs

        # sigmoid → [0,1]
        pred = torch.sigmoid(pred)

        # 원본 크기로 리사이즈
        pred = F.interpolate(
            pred, size=(self.resolution, self.resolution),
            mode="bilinear", align_corners=False,
        )
        elapsed = time.time() - t0

        # numpy로 변환
        alpha = pred.squeeze().cpu().float().numpy()  # HxW [0,1]

        # 정사각형 패딩 제거 → 원본 비율 복원
        alpha = _unpad_square(alpha, orig_h, orig_w)

        # 원본 크기로 리사이즈
        if alpha.shape != (orig_h, orig_w):
            alpha = cv2.resize(alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # 후처리
        if threshold > 0:
            alpha = np.where(alpha > threshold, alpha, 0.0).astype(np.float32)

        if refine:
            alpha = _refine_alpha(alpha)

        alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)

        print(f"  Matting: {orig_w}×{orig_h} → {self.resolution}² "
              f"→ {elapsed:.3f}s ({self.device})")

        return alpha

    def extract_from_file(
        self,
        path: str | Path,
        output_path: Optional[str | Path] = None,
        **kwargs,
    ) -> np.ndarray:
        """파일에서 알파 매트 추출.

        Args:
            path: 입력 이미지 경로
            output_path: 알파 마스크 저장 경로 (None이면 저장 안 함)
            **kwargs: extract()에 전달할 추가 인자

        Returns:
            alpha: HxW float32 [0,1]
        """
        from PIL import Image as PILImage
        img = PILImage.open(path).convert("RGB")
        image = np.array(img)

        alpha = self.extract(image, **kwargs)

        if output_path is not None:
            alpha_u8 = (alpha * 255).astype(np.uint8)
            cv2.imwrite(str(output_path), alpha_u8)
            print(f"  Saved: {output_path}")

        return alpha

    def extract_batch(
        self,
        images: list[np.ndarray],
        **kwargs,
    ) -> list[np.ndarray]:
        """배치 추출 (순차 처리, 향후 배치 추론 확장 가능)."""
        return [self.extract(img, **kwargs) for img in images]


# ── 내부 유틸 ─────────────────────────────────────────────────────────────────

def _resize_pad_square(img: np.ndarray, target_size: int) -> np.ndarray:
    """이미지를 정사각형으로 패딩 + 리사이즈.

    BiRefNet은 정사각형 입력을 기대. 원본 비율 유지하면서 패딩.
    """
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 패딩으로 정사각형 만들기
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized

    return canvas


def _unpad_square(alpha: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """정사각형 패딩 제거."""
    sq_size = alpha.shape[0]
    scale = sq_size / max(orig_h, orig_w)
    new_h, new_w = int(orig_h * scale), int(orig_w * scale)

    y_off = (sq_size - new_h) // 2
    x_off = (sq_size - new_w) // 2

    return alpha[y_off:y_off+new_h, x_off:x_off+new_w]


def _refine_alpha(alpha: np.ndarray, morph_size: int = 3) -> np.ndarray:
    """알파 매트 후처리: 작은 구멍 채우기 + 노이즈 제거.

    보수적 후처리 — 디테일 손실 최소화.
    """
    # 작은 노이즈 제거 (very small opening)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    # 내부 구멍 채우기 (small closing)
    alpha_u8 = (alpha * 255).astype(np.uint8)
    alpha_u8 = cv2.morphologyEx(alpha_u8, cv2.MORPH_CLOSE, kernel, iterations=1)
    # 외부 노이즈 제거 (small opening)
    alpha_u8 = cv2.morphologyEx(alpha_u8, cv2.MORPH_OPEN, kernel, iterations=1)

    return alpha_u8.astype(np.float32) / 255.0


# ── Skin Mask 생성 (MediaPipe 기반) ──────────────────────────────────────────

def generate_skin_mask(
    image: np.ndarray,
    method: Literal["ycrcb", "mediapipe"] = "ycrcb",
) -> np.ndarray:
    """피부 마스크 생성.

    Args:
        image: HxWx3 uint8 또는 float32 RGB
        method: "ycrcb" (빠름, 대략적) 또는 "mediapipe" (정확, 느림)

    Returns:
        skin_mask: HxW float32 [0,1]
    """
    if image.dtype in (np.float32, np.float64):
        img_u8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    else:
        img_u8 = image

    if method == "ycrcb":
        return _skin_mask_ycrcb(img_u8)
    elif method == "mediapipe":
        return _skin_mask_mediapipe(img_u8)
    else:
        raise ValueError(f"Unknown method: {method}")


def _skin_mask_ycrcb(img_u8: np.ndarray) -> np.ndarray:
    """YCrCb 색공간 기반 스킨 마스크 (빠름, 대략적)."""
    ycrcb = cv2.cvtColor(img_u8, cv2.COLOR_RGB2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=5)
    return mask.astype(np.float32) / 255.0


def _skin_mask_mediapipe(img_u8: np.ndarray) -> np.ndarray:
    """MediaPipe Face Mesh 기반 스킨 마스크 (정확)."""
    try:
        import mediapipe as mp
    except ImportError:
        print("⚠️ mediapipe not available, falling back to YCrCb")
        return _skin_mask_ycrcb(img_u8)

    mp_face_mesh = mp.solutions.face_mesh
    H, W = img_u8.shape[:2]
    mask = np.zeros((H, W), dtype=np.float32)

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=2,
        refine_landmarks=True,
    ) as face_mesh:
        results = face_mesh.process(img_u8)
        if not results.multi_face_landmarks:
            return _skin_mask_ycrcb(img_u8)

        for face_landmarks in results.multi_face_landmarks:
            # 얼굴 외곽 + 이마 랜드마크로 convex hull
            # Face mesh의 silhouette indices (외곽선)
            FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
                         361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
                         176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
                         162, 21, 54, 103, 67, 109]

            points = []
            for idx in FACE_OVAL:
                lm = face_landmarks.landmark[idx]
                points.append([int(lm.x * W), int(lm.y * H)])

            points = np.array(points, dtype=np.int32)
            cv2.fillConvexPoly(mask, points, 1.0)

    # 눈, 입, 눈썹 제외 (간략 버전: YCrCb 마스크와 교차)
    ycrcb_mask = _skin_mask_ycrcb(img_u8)
    # face mesh 영역 내에서 YCrCb skin 필터 적용
    combined = mask * ycrcb_mask
    # smooth
    combined = cv2.GaussianBlur(combined, (0, 0), sigmaX=3)

    return np.clip(combined, 0, 1).astype(np.float32)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    """커맨드라인 매팅 실행."""
    import argparse
    parser = argparse.ArgumentParser(description="BiRefNet-HR Alpha Matte Extraction")
    parser.add_argument("input", help="입력 이미지 경로")
    parser.add_argument("-o", "--output", default=None, help="알파 마스크 출력 경로")
    parser.add_argument("--resolution", type=int, default=2048, help="추론 해상도 (기본 2048)")
    parser.add_argument("--device", default="auto", help="디바이스 (auto/cuda/cpu)")
    parser.add_argument("--threshold", type=float, default=0.0, help="이진화 임계값 (0=soft)")
    parser.add_argument("--no-refine", action="store_true", help="후처리 비활성화")
    parser.add_argument("--skin-mask", default=None, help="스킨 마스크 출력 경로")
    parser.add_argument("--skin-method", default="ycrcb", choices=["ycrcb", "mediapipe"])
    args = parser.parse_args()

    # 출력 경로 기본값
    input_path = Path(args.input)
    if args.output is None:
        args.output = input_path.with_stem(input_path.stem + "_alpha").with_suffix(".png")

    # 매팅
    matter = BiRefNetMatter(
        device=args.device,
        resolution=args.resolution,
    )
    alpha = matter.extract_from_file(
        args.input,
        output_path=args.output,
        threshold=args.threshold,
        refine=not args.no_refine,
    )

    # 스킨 마스크
    if args.skin_mask:
        from PIL import Image as PILImage
        img = np.array(PILImage.open(args.input).convert("RGB"))
        skin = generate_skin_mask(img, method=args.skin_method)
        skin_u8 = (skin * 255).astype(np.uint8)
        cv2.imwrite(args.skin_mask, skin_u8)
        print(f"  Skin mask: {args.skin_mask}")

    print("Done.")


if __name__ == "__main__":
    main()
