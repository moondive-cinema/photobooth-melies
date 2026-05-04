"""experiment_vitmatte.py — ViTMatte proof-of-value 실험 도구

BiRefNet HR-matting 단독 vs (BiRefNet → trimap → ViTMatte) 2-stage 매팅을
동일 입력에 대해 비교하여 품질 차이를 시각화.

이 스크립트는 product 코드가 아니며 v1.6 compositing 파이프라인을 호출하지 않음.
실험 데이터 수집 후 결과에 따라 v1.2 본 명세를 작성하기 위한 1회용 도구.

사용:
    uv run python tools/experiment_vitmatte.py portrait.jpg
    uv run python tools/experiment_vitmatte.py portrait.jpg \\
        --erode-inner 8 --erode-outer 16
    uv run python tools/experiment_vitmatte.py portrait.jpg \\
        --bg-comparison black,white,green

v1.0 — 초기 실험 (2026-05-04)
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from compositing_proto.matting.birefnet_matting import BiRefNetMatter  # noqa: E402
from tools.preview_matting import BG_COLORS  # noqa: E402


# ── 디바이스 / 메모리 ─────────────────────────────────────────────────────────

def _resolve_device(device: str) -> str:
    import torch
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


def _gc_and_clear_cache() -> None:
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── Trimap 생성 ──────────────────────────────────────────────────────────────

def generate_trimap(
    alpha: np.ndarray,
    erode_inner: int = 8,
    erode_outer: int = 16,
    kernel_size: int = 3,
) -> np.ndarray:
    """coarse alpha에서 자동 trimap 생성.

    Args:
        alpha: HxW float32 [0,1]
        erode_inner: FG 영역 안쪽 erosion 횟수 (definite-FG 좁힘)
        erode_outer: BG 영역 안쪽 erosion 횟수 (definite-BG 좁힘 = unknown 띠 넓힘)
        kernel_size: ellipse kernel (odd integer)

    Returns:
        trimap: HxW uint8 (0=BG, 128=unknown, 255=FG)
    """
    binary = (alpha > 0.5).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    fg_certain = cv2.erode(binary, kernel, iterations=erode_inner)
    bg_certain = cv2.erode(1 - binary, kernel, iterations=erode_outer)

    trimap = np.full_like(binary, 128, dtype=np.uint8)
    trimap[bg_certain == 1] = 0
    trimap[fg_certain == 1] = 255
    return trimap


# ── ViTMatte 추론 ────────────────────────────────────────────────────────────

def run_vitmatte(
    image_rgb_uint8: np.ndarray,
    trimap_uint8: np.ndarray,
    device: str,
    target_resolution: int,
    model_id: str = "hustvl/vitmatte-small-composition-1k",
) -> tuple[np.ndarray, dict[str, float]]:
    """ViTMatte 추론.

    Args:
        image_rgb_uint8: HxWx3 uint8 RGB
        trimap_uint8: HxW uint8 (0=BG, 128=unknown, 255=FG)
        device: torch device string
        target_resolution: 긴 변 기준 추론 해상도
        model_id: HuggingFace 모델 ID

    Returns:
        (alpha, timings): alpha = HxW float32 [0,1] (원본 해상도),
                           timings = {load, infer}
    """
    import torch
    from PIL import Image
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor

    timings: dict[str, float] = {}

    t0 = time.time()
    processor = VitMatteImageProcessor.from_pretrained(model_id)
    model = VitMatteForImageMatting.from_pretrained(model_id).to(device).eval()
    timings["load"] = time.time() - t0

    orig_h, orig_w = image_rgb_uint8.shape[:2]
    scale = target_resolution / max(orig_h, orig_w)
    if scale < 1.0:
        new_h, new_w = int(orig_h * scale), int(orig_w * scale)
        pil_image_inf = Image.fromarray(image_rgb_uint8).resize(
            (new_w, new_h), Image.BILINEAR
        )
        pil_trimap_inf = Image.fromarray(trimap_uint8).resize(
            (new_w, new_h), Image.NEAREST
        )
    else:
        pil_image_inf = Image.fromarray(image_rgb_uint8)
        pil_trimap_inf = Image.fromarray(trimap_uint8)

    inf_w, inf_h = pil_image_inf.size  # PIL: (W, H)
    print(f"  [debug] orig (H,W)        = ({orig_h}, {orig_w})")
    print(f"  [debug] resized PIL (H,W) = ({inf_h}, {inf_w})")

    inputs = processor(images=pil_image_inf, trimaps=pil_trimap_inf, return_tensors="pt")
    pv_shape = tuple(inputs["pixel_values"].shape)
    print(f"  [debug] pixel_values.shape = {pv_shape}")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    t1 = time.time()
    try:
        with torch.no_grad():
            outputs = model(**inputs)
    except RuntimeError as e:
        if device == "mps":
            print(f"  ⚠️ MPS inference failed ({e}), falling back to CPU")
            model = model.to("cpu")
            inputs = {k: v.to("cpu") for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
        else:
            raise

    if not hasattr(outputs, "alphas"):
        raise RuntimeError(
            f"ViTMatte output has no 'alphas' attribute. "
            f"Available: {[a for a in dir(outputs) if not a.startswith('_')]}"
        )

    print(f"  [debug] alphas.shape       = {tuple(outputs.alphas.shape)}")

    alpha = outputs.alphas[0, 0].cpu().float().numpy()
    timings["infer"] = time.time() - t1

    print(f"  [debug] alpha (H,W) raw    = {alpha.shape}")

    # ViTMatteImageProcessor pads to size_divisibility=32 (bottom-right).
    # Crop padding off before resizing back to original resolution, otherwise
    # the alpha gets stretched and content shifts.
    if alpha.shape != (inf_h, inf_w):
        alpha = alpha[:inf_h, :inf_w]
        print(f"  [debug] alpha (H,W) unpad  = {alpha.shape}")

    if alpha.shape != (orig_h, orig_w):
        alpha = cv2.resize(alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)

    del model, processor, inputs, outputs
    _gc_and_clear_cache()

    return alpha, timings


# ── 합성 / 시각화 ────────────────────────────────────────────────────────────

def simple_over_compose(
    image_rgb_uint8: np.ndarray,
    alpha: np.ndarray,
    bg_rgb_unit: tuple[float, float, float],
) -> np.ndarray:
    """sRGB 도메인 단순 over composite."""
    alpha_3 = alpha[..., None].astype(np.float32)
    fg = image_rgb_uint8.astype(np.float32)
    bg = np.full_like(fg, np.array(bg_rgb_unit, dtype=np.float32) * 255.0)
    out = alpha_3 * fg + (1.0 - alpha_3) * bg
    return np.clip(out, 0, 255).astype(np.uint8)


def side_by_side(
    left: np.ndarray,
    right: np.ndarray,
    label_left: str,
    label_right: str,
    gap_px: int = 8,
) -> np.ndarray:
    h = max(left.shape[0], right.shape[0])
    label_h = 40
    canvas_w = left.shape[1] + right.shape[1] + gap_px
    canvas = np.full((h + label_h, canvas_w, 3), 255, dtype=np.uint8)

    canvas[label_h:label_h + left.shape[0], :left.shape[1]] = left
    canvas[label_h:label_h + right.shape[0], left.shape[1] + gap_px:] = right

    cv2.putText(canvas, label_left, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 0, 0), 2)
    cv2.putText(canvas, label_right,
                (left.shape[1] + gap_px + 10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return canvas


# ── I/O 헬퍼 ─────────────────────────────────────────────────────────────────

def _save_rgb(path: Path, image_rgb_uint8: np.ndarray) -> None:
    bgr = cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def _save_alpha(path: Path, alpha: np.ndarray) -> None:
    alpha_u8 = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(path), alpha_u8)


def _save_gray(path: Path, gray_u8: np.ndarray) -> None:
    cv2.imwrite(str(path), gray_u8)


def _load_rgb(path: Path) -> np.ndarray:
    from PIL import Image
    return np.array(Image.open(path).convert("RGB"))


# ── 리포트 ───────────────────────────────────────────────────────────────────

def write_report(
    path: Path,
    *,
    input_path: Path,
    image_shape: tuple[int, int],
    args: argparse.Namespace,
    trimap: np.ndarray,
    coarse_alpha: np.ndarray,
    fine_alpha: np.ndarray | None,
    timings: dict[str, float],
    saved_files: list[str],
) -> None:
    h, w = image_shape
    total_px = h * w
    fg_px = int((trimap == 255).sum())
    bg_px = int((trimap == 0).sum())
    unk_px = int((trimap == 128).sum())

    lines: list[str] = []
    lines.append("ViTMatte Proof-of-Value Experiment Report")
    lines.append("=" * 42)
    lines.append("")
    lines.append(f"Input: {input_path.name} ({w} × {h})")
    lines.append(f"Date: {time.strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("--- Settings ---")
    lines.append(f"Device:                {args.device}")
    lines.append(f"BiRefNet resolution:   {args.birefnet_resolution}")
    lines.append(f"ViTMatte resolution:   {args.vitmatte_resolution}")
    lines.append(f"Erode inner:           {args.erode_inner} iterations")
    lines.append(f"Erode outer:           {args.erode_outer} iterations")
    lines.append(f"Erode kernel:          {args.erode_kernel}×{args.erode_kernel} ellipse")
    lines.append(f"Alpha gamma (ViTMatte): {args.alpha_gamma}")
    lines.append("")
    lines.append("--- Trimap Statistics ---")
    lines.append(f"Definite FG pixels:    {fg_px:>12,} ({100 * fg_px / total_px:.2f}%)")
    lines.append(f"Definite BG pixels:    {bg_px:>12,} ({100 * bg_px / total_px:.2f}%)")
    lines.append(f"Unknown pixels:        {unk_px:>12,} ({100 * unk_px / total_px:.2f}%)")
    lines.append("")
    lines.append("--- Alpha Comparison ---")
    lines.append(
        f"BiRefNet alpha range:        [{coarse_alpha.min():.3f}, {coarse_alpha.max():.3f}]"
    )
    if fine_alpha is not None:
        lines.append(
            f"ViTMatte alpha range:        [{fine_alpha.min():.3f}, {fine_alpha.max():.3f}]"
        )
        diff = np.abs(coarse_alpha - fine_alpha)
        unknown_mask = trimap == 128
        mean_full = float(diff.mean())
        mean_unknown = (
            float(diff[unknown_mask].mean()) if unknown_mask.any() else 0.0
        )
        max_diff = float(diff.max())
        gt_01 = int((diff > 0.1).sum())
        gt_03 = int((diff > 0.3).sum())
        lines.append(f"Mean abs diff (full image):   {mean_full:.4f}")
        lines.append(f"Mean abs diff (unknown only): {mean_unknown:.4f}")
        lines.append(f"Max abs diff:                 {max_diff:.4f}")
        lines.append(f"Pixels with diff > 0.1:      {gt_01:>12,} ({100 * gt_01 / total_px:.2f}%)")
        lines.append(f"Pixels with diff > 0.3:      {gt_03:>12,} ({100 * gt_03 / total_px:.2f}%)")
    else:
        lines.append("ViTMatte: skipped (--skip-vitmatte)")
    lines.append("")
    lines.append("--- Inference Time ---")
    for k, v in timings.items():
        lines.append(f"{k + ':':<22} {v:.2f}s")
    lines.append("")
    lines.append("--- Files Saved ---")
    for f in saved_files:
        lines.append(f"  {f}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ViTMatte proof-of-value experiment (BiRefNet vs BiRefNet→ViTMatte)",
    )
    p.add_argument("input", help="입력 이미지 경로")
    p.add_argument("-o", "--out-dir", default=None,
                   help="출력 디렉토리 (기본: <input_stem>_vitmatte_exp/)")
    p.add_argument("--device", default="auto",
                   help="디바이스 (auto/mps/cpu/cuda)")
    p.add_argument("--birefnet-resolution", type=int, default=1024,
                   help="BiRefNet 추론 해상도")
    p.add_argument("--vitmatte-resolution", type=int, default=1024,
                   help="ViTMatte 추론 해상도 (긴 변 기준)")
    p.add_argument("--erode-inner", type=int, default=8,
                   help="trimap FG erosion iterations")
    p.add_argument("--erode-outer", type=int, default=16,
                   help="trimap BG erosion iterations")
    p.add_argument("--erode-kernel", type=int, default=3,
                   help="erosion kernel size (odd)")
    # sweep 결과 sRGB 단순 합성 환경에서 1.5가 sweet spot.
    # v1.6 파이프라인 통합 시 재검증 필요 (Linear RGB compositing, light_wrap, edge_blend, Path B와의 상호작용).
    p.add_argument("--alpha-gamma", type=float, default=1.5,
                   help="ViTMatte alpha 후처리 gamma (alpha **= gamma). "
                        "1.0=비활성, >1.0=stricter (외곽 약화), <1.0=more generous (falloff 확장). "
                        "VFX 표준 alpha gamma 패턴 — BiRefNet 출력에는 적용하지 않아 ViTMatte 후처리 효과를 분리 평가.")
    p.add_argument("--bg-comparison", default="black,white,gray",
                   help="합성 비교용 BG 컬러 (콤마 구분)")
    p.add_argument("--skip-vitmatte", action="store_true",
                   help="BiRefNet 결과만 보고 싶을 때 디버그용")
    p.add_argument("--save-intermediate", action="store_true", default=True,
                   help="trimap 등 중간 결과도 저장 (기본 True)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: input not found: {input_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else \
        input_path.parent / f"{input_path.stem}_vitmatte_exp"
    out_dir.mkdir(parents=True, exist_ok=True)

    bg_keys = [k.strip() for k in args.bg_comparison.split(",") if k.strip()]
    for k in bg_keys:
        if k not in BG_COLORS:
            print(f"Error: unknown BG color '{k}'. "
                  f"Available: {list(BG_COLORS.keys())}", file=sys.stderr)
            return 1

    args.device = _resolve_device(args.device)
    print(f"[experiment_vitmatte] device={args.device}, out={out_dir}")

    # ── 1. 입력 로드 ─────────────────────────────────────────────────────────
    image = _load_rgb(input_path)
    print(f"[1/6] Loaded {input_path.name} {image.shape[1]}×{image.shape[0]}")
    _save_rgb(out_dir / "00_input.png", image)

    saved: list[str] = ["00_input.png"]
    timings: dict[str, float] = {}

    # ── 2. BiRefNet ──────────────────────────────────────────────────────────
    print("[2/6] BiRefNet matting...")
    t0 = time.time()
    birefnet = BiRefNetMatter(device=args.device, resolution=args.birefnet_resolution)
    timings["birefnet_load"] = time.time() - t0

    t1 = time.time()
    coarse_alpha = birefnet.extract(image)
    timings["birefnet_infer"] = time.time() - t1
    _save_alpha(out_dir / "01_birefnet_alpha.png", coarse_alpha)
    saved.append("01_birefnet_alpha.png")

    del birefnet
    _gc_and_clear_cache()

    # ── 3. Trimap ────────────────────────────────────────────────────────────
    print("[3/6] Generating trimap...")
    t2 = time.time()
    trimap = generate_trimap(
        coarse_alpha,
        erode_inner=args.erode_inner,
        erode_outer=args.erode_outer,
        kernel_size=args.erode_kernel,
    )
    timings["trimap_gen"] = time.time() - t2
    if args.save_intermediate:
        _save_gray(out_dir / "02_trimap.png", trimap)
        saved.append("02_trimap.png")

    # ── 4. ViTMatte ──────────────────────────────────────────────────────────
    fine_alpha: np.ndarray | None = None
    if not args.skip_vitmatte:
        print("[4/6] ViTMatte refinement...")
        try:
            fine_alpha, vm_timings = run_vitmatte(
                image, trimap,
                device=args.device,
                target_resolution=args.vitmatte_resolution,
            )
            timings["vitmatte_load"] = vm_timings["load"]
            timings["vitmatte_infer"] = vm_timings["infer"]

            # VFX 표준 alpha gamma — ViTMatte 출력 직후, 다운스트림 (diff/composite) 전에 적용.
            if args.alpha_gamma != 1.0:
                fine_alpha = np.clip(
                    np.power(fine_alpha, args.alpha_gamma), 0.0, 1.0
                ).astype(np.float32)
                print(f"  Applied alpha gamma = {args.alpha_gamma}")

            _save_alpha(out_dir / "03_vitmatte_alpha.png", fine_alpha)
            saved.append("03_vitmatte_alpha.png")

            diff = np.abs(coarse_alpha - fine_alpha)
            _save_alpha(out_dir / "04_alpha_diff_x4.png", np.clip(diff * 4, 0, 1))
            saved.append("04_alpha_diff_x4.png")
        except Exception as e:
            print(f"  ⚠️ ViTMatte failed: {e}")
            import traceback as tb
            tb.print_exc()
            fine_alpha = None
    else:
        print("[4/6] ViTMatte skipped (--skip-vitmatte)")

    # ── 5. BG 합성 비교 ──────────────────────────────────────────────────────
    print(f"[5/6] Composing on backgrounds: {bg_keys}")
    for color_name in bg_keys:
        bg_rgb = BG_COLORS[color_name]

        bn_comp = simple_over_compose(image, coarse_alpha, bg_rgb)
        bn_name = f"10_birefnet_on_{color_name}.png"
        _save_rgb(out_dir / bn_name, bn_comp)
        saved.append(bn_name)

        if fine_alpha is not None:
            vm_comp = simple_over_compose(image, fine_alpha, bg_rgb)
            vm_name = f"11_vitmatte_on_{color_name}.png"
            _save_rgb(out_dir / vm_name, vm_comp)
            saved.append(vm_name)

            sbs = side_by_side(
                bn_comp, vm_comp,
                label_left="BiRefNet", label_right="ViTMatte",
            )
            sbs_name = f"20_side_by_side_{color_name}.png"
            _save_rgb(out_dir / sbs_name, sbs)
            saved.append(sbs_name)

    # ── 6. 리포트 ────────────────────────────────────────────────────────────
    print("[6/6] Writing report...")
    timings["total"] = sum(v for k, v in timings.items() if k != "total")
    write_report(
        out_dir / "report.txt",
        input_path=input_path,
        image_shape=image.shape[:2],
        args=args,
        trimap=trimap,
        coarse_alpha=coarse_alpha,
        fine_alpha=fine_alpha,
        timings=timings,
        saved_files=saved,
    )
    saved.append("report.txt")

    print(f"\nDone. Output: {out_dir}")
    print(f"Total time: {timings['total']:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
