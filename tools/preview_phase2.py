"""tools/preview_phase2.py — Phase 2 (tone_match + cast_match) 시각 검증 스크립트.

목적:
- Phase 2-A `match_strength` default 결정용 자료 생성
- Phase 2-B `strength_*` 조합 default 결정용 자료 생성 (--strength-grid)
- Alpha gating 동작 시각 확인 (헤어 엣지 잔여 검증)

사용법:
    python tools/preview_phase2.py --bg-dir data/bg_candidates
    python tools/preview_phase2.py --bg-dir data/bg_candidates --strength-grid

본 스크립트는 도구만 제공. default 확정은 출력물 보고 결정 후 별도 commit.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# 매팅 모듈은 프로젝트 루트의 matting/ 패키지 (compositing_proto wheel에 미포함).
# uv 설치 경로에 없으므로 프로젝트 루트를 sys.path에 추가.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from matting.birefnet_matting import BiRefNetMatter  # noqa: E402

from compositing_proto.core.cast_match import CastMatchPreset, apply_cast_match
from compositing_proto.core.color_analysis import (
    BgColorAnalysis,
    FgColorAnalysis,
    analyze_bg,
    analyze_fg,
)
from compositing_proto.core.colorspace import oklab_to_srgb, srgb_to_oklab
from compositing_proto.core.tone_match import ToneMatchPreset, apply_tone_match


# ---------------------------------------------------------------------------
# Strength configurations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrengthConfig:
    label: str
    shadow: float
    midtone: float
    highlight: float

    @property
    def filename_tag(self) -> str:
        return (
            f"sh{int(round(self.shadow * 100)):03d}"
            f"_md{int(round(self.midtone * 100)):03d}"
            f"_hl{int(round(self.highlight * 100)):03d}"
        )


_DEFAULT = StrengthConfig("default", 0.75, 0.25, 0.00)
_STRENGTH_GRID = [
    _DEFAULT,
    StrengthConfig("weak",      0.50, 0.15, 0.00),
    StrengthConfig("strong",    1.00, 0.40, 0.00),
    StrengthConfig("mid_heavy", 0.50, 0.50, 0.00),
]


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


_IMG_EXTS = {".png", ".jpg", ".jpeg"}


def _enumerate_images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in _IMG_EXTS)


def _load_srgb(path: Path) -> np.ndarray:
    """uint8 BGR (cv2) → float32 sRGB [0,1] (RGB)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _save_srgb(path: Path, img_srgb: np.ndarray) -> None:
    """float32 sRGB [0,1] (RGB) → uint8 BGR (cv2) PNG."""
    arr = (np.clip(img_srgb, 0.0, 1.0) * 255).astype(np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


# ---------------------------------------------------------------------------
# Alpha cache
# ---------------------------------------------------------------------------


def _cache_path(cache_dir: Path, fg_path: Path) -> Path:
    mtime = int(fg_path.stat().st_mtime)
    return cache_dir / f"{fg_path.stem}__{mtime}.alpha.png"


def _load_alpha_cache(cache_path: Path) -> np.ndarray:
    arr = cv2.imread(str(cache_path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise RuntimeError(f"failed to read cache: {cache_path}")
    return arr.astype(np.float32) / 255.0


def _save_alpha_cache(cache_path: Path, alpha: np.ndarray) -> None:
    arr = (np.clip(alpha, 0.0, 1.0) * 255).astype(np.uint8)
    cv2.imwrite(str(cache_path), arr)


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def _composite(
    fg_srgb: np.ndarray,
    alpha: np.ndarray,
    bg_srgb: np.ndarray,
    fg_an: FgColorAnalysis,
    bg_an: BgColorAnalysis,
    tm_strength: float,
    cfg: StrengthConfig,
) -> np.ndarray:
    """tone_match → cast_match → straight alpha-over."""
    fg_oklab = srgb_to_oklab(fg_srgb)

    tm_preset = ToneMatchPreset(match_strength=tm_strength)
    fg_oklab = apply_tone_match(fg_oklab, fg_an, bg_an, tm_preset)

    # confidence 미곱 — 의미 모호성 미해결 (handover doc §4)
    cm_preset = CastMatchPreset(
        a=bg_an.cast_a,
        b=bg_an.cast_b,
        strength_shadow=cfg.shadow,
        strength_midtone=cfg.midtone,
        strength_highlight=cfg.highlight,
    )
    fg_oklab = apply_cast_match(fg_oklab, cm_preset, alpha=alpha)

    fg_srgb_out = oklab_to_srgb(fg_oklab)

    # FG/BG 해상도 다르면 BG를 FG에 맞춰 리사이즈
    if bg_srgb.shape[:2] != fg_srgb_out.shape[:2]:
        bg_resized = cv2.resize(
            bg_srgb,
            (fg_srgb_out.shape[1], fg_srgb_out.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    else:
        bg_resized = bg_srgb

    a3 = alpha[..., None]
    composite = fg_srgb_out * a3 + bg_resized * (1.0 - a3)
    return np.clip(composite, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


def _label_image(img_uint8: np.ndarray, label: str) -> np.ndarray:
    """좌상단에 stroke된 텍스트 라벨. img_uint8는 BGR uint8 (cv2 호환)."""
    out = img_uint8.copy()
    pos = (10, 30)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    cv2.putText(out, label, pos, font, scale, (0, 0, 0), thickness=4, lineType=cv2.LINE_AA)
    cv2.putText(out, label, pos, font, scale, (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
    return out


def _to_bgr_uint8(img_srgb: np.ndarray) -> np.ndarray:
    arr = (np.clip(img_srgb, 0.0, 1.0) * 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _hconcat_grid(panels: list[tuple[str, np.ndarray]]) -> np.ndarray:
    """라벨된 패널들을 가로로 hconcat. 모든 패널 동일 크기 가정."""
    cells = []
    for label, srgb in panels:
        bgr = _to_bgr_uint8(srgb)
        cells.append(_label_image(bgr, label))
    return cv2.hconcat(cells)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def _process(args: argparse.Namespace) -> int:
    bg_dir = Path(args.bg_dir)
    fg_dir = Path(args.fg_dir)
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)

    individual_dir = output_dir / "individual"
    grid_dir = output_dir / "grid"
    for d in (individual_dir, grid_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    bg_paths = _enumerate_images(bg_dir)
    fg_paths = _enumerate_images(fg_dir)
    print(f"BGs: {len(bg_paths)}  FGs: {len(fg_paths)}")
    if not bg_paths or not fg_paths:
        print("Nothing to process (empty BG or FG directory).")
        return 0

    configs = _STRENGTH_GRID if args.strength_grid else [_DEFAULT]
    print(f"Strength configs: {[c.label for c in configs]}")
    print(f"match_strength: {args.match_strength}")

    # BG 분석 캐시 (BG당 1회)
    bg_cache: dict[str, tuple[np.ndarray, BgColorAnalysis]] = {}

    # Lazy BiRefNet 인스턴스
    matter: BiRefNetMatter | None = None

    t_start = time.time()
    for fg_idx, fg_path in enumerate(fg_paths, start=1):
        print(f"\n[FG {fg_idx}/{len(fg_paths)}] {fg_path.name}")
        fg_srgb = _load_srgb(fg_path)

        # Alpha (cache hit/miss)
        alpha_cache_path = _cache_path(cache_dir, fg_path)
        if alpha_cache_path.exists():
            alpha = _load_alpha_cache(alpha_cache_path)
            print(f"  alpha: cache hit ({alpha_cache_path.name})")
            if alpha.shape != fg_srgb.shape[:2]:
                print(f"  ⚠️ cache shape {alpha.shape} ≠ FG {fg_srgb.shape[:2]}, re-extracting")
                alpha_cache_path.unlink()
        if not alpha_cache_path.exists():
            if matter is None:
                matter = BiRefNetMatter(
                    device="auto", resolution=args.matting_resolution
                )
            # threshold=0.0: soft matte (alpha gating 검증 위함)
            fg_uint8 = (fg_srgb * 255).astype(np.uint8)
            alpha = matter.extract(fg_uint8, threshold=0.0, refine=True)
            _save_alpha_cache(alpha_cache_path, alpha)
            print(f"  alpha: cache miss → saved {alpha_cache_path.name}")

        fg_an = analyze_fg(fg_srgb, alpha)

        for bg_idx, bg_path in enumerate(bg_paths, start=1):
            cache_key = bg_path.name
            if cache_key not in bg_cache:
                bg_srgb = _load_srgb(bg_path)
                bg_an = analyze_bg(bg_srgb)
                bg_cache[cache_key] = (bg_srgb, bg_an)
            bg_srgb, bg_an = bg_cache[cache_key]
            print(f"  [BG {bg_idx}/{len(bg_paths)}] {bg_path.name}")

            grid_panels: list[tuple[str, np.ndarray]] = []
            for cfg in configs:
                composite = _composite(
                    fg_srgb, alpha, bg_srgb,
                    fg_an, bg_an,
                    args.match_strength, cfg,
                )
                out_name = f"{fg_path.stem}__{bg_path.stem}__{cfg.filename_tag}.png"
                _save_srgb(individual_dir / out_name, composite)
                grid_panels.append((cfg.label, composite))

            if args.strength_grid:
                grid_img = _hconcat_grid(grid_panels)
                grid_name = f"{fg_path.stem}__{bg_path.stem}__grid.png"
                cv2.imwrite(str(grid_dir / grid_name), grid_img)

    elapsed = time.time() - t_start
    n_pairs = len(bg_paths) * len(fg_paths)
    print(f"\nDone. {n_pairs} (BG × FG) pairs × {len(configs)} configs in {elapsed:.1f}s")
    print(f"Output: {output_dir}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Phase 2 (tone_match + cast_match) preview generator",
    )
    p.add_argument("--bg-dir", type=Path, required=True, help="BG 이미지 디렉토리")
    p.add_argument("--fg-dir", type=Path, default=Path("data/fg_samples"))
    p.add_argument("--output-dir", type=Path, default=Path("output/phase2_preview"))
    p.add_argument("--cache-dir", type=Path, default=Path(".cache/alpha"))
    p.add_argument(
        "--strength-grid",
        action="store_true",
        help="strength config 4종 매트릭스 생성. 기본은 default 1종만.",
    )
    p.add_argument(
        "--match-strength",
        type=float,
        default=1.0,
        help="ToneMatchPreset.match_strength (default 1.0)",
    )
    p.add_argument(
        "--matting-resolution",
        type=int,
        default=2048,
        help="BiRefNet 추론 해상도 (default 2048)",
    )
    args = p.parse_args()
    return _process(args)


if __name__ == "__main__":
    sys.exit(main())
