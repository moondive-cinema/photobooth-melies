"""preview_matting.py — 매트 품질 시각 검증 도구

선택한 FG 이미지를 8개 단색 BG에 합성하여 매트 외곽 품질을 가시화.
BG 팔레트: black / gray / white / blue / green / magenta / orange / brown.
컬러는 50% saturation @ value=1.0 (HSV), brown만 value=0.4.

이 도구는 v1.6 compositing 파이프라인을 호출하지 않음 — 단순 sRGB over composite로
매트 자체의 외곽 품질만 평가.

사용:
    uv run python tools/preview_matting.py portrait.jpg
    uv run python tools/preview_matting.py portrait.jpg --bg blue
    uv run python tools/preview_matting.py portrait.jpg --resolution 2048 --device cuda

v1.0 — 초기 구현 (birefnet_matting v1.1 동반)
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from compositing_proto.matting.birefnet_matting import BiRefNetMatter  # noqa: E402


# 8개 BG 컬러 — 매트 검증용 고정 팔레트.
# Brightness 3종: black/gray/white
# Hue 5종: 50% saturation @ value=1.0 (HSV) — brown만 value=0.4 (어두운 오렌지)
BG_COLORS: dict[str, tuple[float, float, float]] = {
    "black":   (0.00, 0.00, 0.00),
    "gray":    (0.50, 0.50, 0.50),
    "white":   (1.00, 1.00, 1.00),
    "blue":    (0.50, 0.50, 1.00),  # HSV(240°, 0.5, 1.0)
    "green":   (0.50, 1.00, 0.50),  # HSV(120°, 0.5, 1.0)
    "magenta": (1.00, 0.50, 1.00),  # HSV(300°, 0.5, 1.0)
    "orange":  (1.00, 0.75, 0.50),  # HSV( 30°, 0.5, 1.0)
    "brown":   (0.40, 0.30, 0.20),  # HSV( 30°, 0.5, 0.4) — 어두운 오렌지
}

GRID_COLS = 4
GRID_ROWS = 2
PANEL_GAP_PX = 6
PANEL_MAX_DIM = 1024


def _composite_over(fg_rgb: np.ndarray, alpha: np.ndarray, bg_rgb01: tuple[float, float, float]) -> np.ndarray:
    """단순 sRGB 도메인 over composite.

    fg_rgb: HxWx3 uint8
    alpha: HxW float32 [0,1]
    bg_rgb01: (R, G, B) sRGB 0~1 float
    Returns: HxWx3 uint8
    """
    a = alpha[..., None].astype(np.float32)
    fg = fg_rgb.astype(np.float32)
    bg = np.array(bg_rgb01, dtype=np.float32) * 255.0
    out = a * fg + (1.0 - a) * bg
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _annotate_panel(panel: np.ndarray, label: str) -> np.ndarray:
    """panel 좌상단에 컬러 이름 텍스트 (검은 박스 + 흰 글자)."""
    out = panel.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.8
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
    pad = 6
    x0, y0 = 10, 10
    cv2.rectangle(out, (x0, y0), (x0 + tw + 2 * pad, y0 + th + 2 * pad + baseline), (0, 0, 0), -1)
    cv2.putText(
        out, label,
        (x0 + pad, y0 + th + pad),
        font, scale, (255, 255, 255), thickness, cv2.LINE_AA,
    )
    return out


def _scale_panel(panel: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = panel.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return panel
    s = max_dim / longest
    new_w, new_h = int(w * s), int(h * s)
    return cv2.resize(panel, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _build_grid(panels: list[np.ndarray], cols: int, rows: int, gap_px: int) -> np.ndarray:
    """동일 크기 panel 리스트를 cols×rows grid로 합침. panel 사이 흰색 구분선."""
    if len(panels) != cols * rows:
        raise ValueError(f"panels {len(panels)} != cols*rows {cols*rows}")

    ph, pw = panels[0].shape[:2]
    grid_h = ph * rows + gap_px * (rows - 1)
    grid_w = pw * cols + gap_px * (cols - 1)
    grid = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)

    for idx, panel in enumerate(panels):
        r, c = divmod(idx, cols)
        y0 = r * (ph + gap_px)
        x0 = c * (pw + gap_px)
        grid[y0:y0 + ph, x0:x0 + pw] = panel

    return grid


def main():
    parser = argparse.ArgumentParser(
        description="매트 품질 시각 검증: 8색 단색 BG 합성"
    )
    parser.add_argument("input", help="입력 이미지 경로 (FG)")
    parser.add_argument("-o", "--out", default=None, help="출력 파일 경로")
    parser.add_argument(
        "--bg", default=None,
        help=f"단일 BG 컬러 모드 ({'/'.join(BG_COLORS.keys())}). 미지정 시 8색 grid."
    )
    parser.add_argument(
        "--resolution", type=int, default=1024,
        help="매팅 추론 해상도 (default 1024 — birefnet_matting 모듈 default와 동기화)",
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
        help="매팅 디바이스 (default auto)",
    )
    parser.add_argument("--alpha-out", default=None, help="알파 마스크 별도 저장 경로 (옵션)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ 입력 파일 없음: {input_path}", file=sys.stderr)
        sys.exit(2)

    if args.bg is not None and args.bg not in BG_COLORS:
        print(
            f"❌ --bg '{args.bg}' 가 BG_COLORS 키에 없음. "
            f"사용 가능: {', '.join(BG_COLORS.keys())}",
            file=sys.stderr,
        )
        sys.exit(2)

    # 입력 이미지 로드 (RGB)
    img_bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        print(f"❌ 이미지 로드 실패: {input_path}", file=sys.stderr)
        sys.exit(2)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 매팅 (한 번만)
    try:
        matter = BiRefNetMatter(device=args.device, resolution=args.resolution)
    except Exception as e:
        print(f"❌ 매팅 모델 로드 실패: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(3)

    alpha = matter.extract(img_rgb, threshold=0.0)

    # 알파 별도 저장 (옵션)
    if args.alpha_out:
        alpha_u8 = (alpha * 255).astype(np.uint8)
        cv2.imwrite(args.alpha_out, alpha_u8)
        print(f"  Alpha saved: {args.alpha_out}")

    # 출력 경로 default
    if args.out is None:
        args.out = str(input_path.with_name(input_path.stem + "_matte_preview.png"))

    if args.bg is not None:
        # 단일 모드
        composite_rgb = _composite_over(img_rgb, alpha, BG_COLORS[args.bg])
        composite_bgr = cv2.cvtColor(composite_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(args.out, composite_bgr)
        print(f"  Single ({args.bg}) saved: {args.out}")
        return

    # Grid 모드 — 8색 모두
    panels = []
    for name, color in BG_COLORS.items():
        comp = _composite_over(img_rgb, alpha, color)
        comp = _scale_panel(comp, PANEL_MAX_DIM)
        comp_bgr = cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)
        panels.append(_annotate_panel(comp_bgr, name))

    grid = _build_grid(panels, GRID_COLS, GRID_ROWS, PANEL_GAP_PX)
    cv2.imwrite(args.out, grid)
    print(f"  Grid (8 colors) saved: {args.out}")


if __name__ == "__main__":
    main()
