"""tools/preview_phase2.py — Phase 2 (anchor_match + cast_match) 시각 검증 스크립트.

목적:
- Phase 2-A v4 anchor matching 결과 검증 (`--match-white/black/mid` 조합)
- Phase 2-B `strength_*` 조합 default 결정용 자료 (`--strength-grid`)
- Alpha gating 동작 시각 확인 (헤어 엣지 잔여 검증)
- BG/FG 측정값 + anchor 정합 + cast 적용량 + 단계별 timing 진단 로그 (콘솔 + CSV)

사용법:
    python tools/preview_phase2.py --bg-dir data/bg_candidates
    python tools/preview_phase2.py --bg-dir data/bg_candidates --strength-grid
    python tools/preview_phase2.py --bg-dir data/bg_candidates --bg-preset-dir data/bg_presets

본 스크립트는 도구만 제공. default 확정은 출력물 보고 결정 후 별도 commit.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from compositing_proto.core.anchor_match import (
    AnchorMatchPreset,
    BgAnchors,
    FgAnchors,
    GAMMA_MAX,
    GAMMA_MIN,
    apply_anchor_match,
)
from compositing_proto.core.cast_match import CastMatchPreset, apply_cast_match
from compositing_proto.core.color_analysis import (
    BgColorAnalysis,
    FgColorAnalysis,
    analyze_bg,
    analyze_fg,
)
from compositing_proto.core.colorspace import oklab_to_srgb, srgb_to_oklab
from compositing_proto.matting.birefnet_matting import BiRefNetMatter
from compositing_proto.preset.bg_anchor_resolver import resolve_bg_anchors
from compositing_proto.preset.cast_resolver import derive_bg_cast_for_match
from compositing_proto.preset.fg_anchor_resolver import resolve_fg_anchors


# ---------------------------------------------------------------------------
# Strength configurations (cast_match)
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
# Composite diagnostics
# ---------------------------------------------------------------------------


@dataclass
class CompositeDiag:
    """한 (FG × BG × cfg) 합성의 측정 결과 — 콘솔 + CSV 양쪽 소비."""

    # FG anchor 입력 (resolver 결과)
    fg_L_mid: float
    fg_L_black: float
    fg_L_white: float

    # BG anchor 진단
    bg_L_mid: float                 # bg_anchors.L_mid (= percentile)
    bg_white_pct: float             # BgColorAnalysis.L_white (raw 99th)
    bg_black_pct: float             # BgColorAnalysis.L_black (raw 1st)
    bg_white_diffuse: float         # bg_anchors.L_white (labeled or estimated)
    bg_black: float                 # bg_anchors.L_black (no specular/diffuse distinction for black)
    bg_white_source: str            # "labeled" | "estimated" | "degenerate_fallback"
    bg_black_source: str

    # AnchorMatchPreset
    match_white: float
    match_black: float
    match_mid: float

    # anchor_match 계산
    target_white: float             # Step 1 결과
    target_black: float
    gamma_target: float             # closed-form gamma (1.0 if match_mid==0)
    gamma_applied: float            # match_mid 적용 후 (1.0 if match_mid==0)

    # cast_match 입력 결정 (v2: white anchor + image-wide 가중)
    cast_a_image_wide: float        # BgColorAnalysis.cast_a
    cast_b_image_wide: float
    cast_a_anchor: float             # bg_anchors.white_a
    cast_b_anchor: float
    cast_weight_label: float         # blend weight (0=image-wide, 1=anchor)
    cast_a_used: float               # apply_cast_match에 실제 입력된 a
    cast_b_used: float

    # cast_match 적용량
    eff_cast_a_mean: float
    eff_cast_b_mean: float
    eff_cast_a_max: float
    eff_cast_b_max: float

    # 출력 (Oklab L 기준, alpha > 0.01 영역만)
    out_L_min: float
    out_L_max: float
    clipped_ratio: float

    # 단계별 시간 (초)
    timings: dict[str, float] = field(default_factory=dict)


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


def _save_srgb(path: Path, img_srgb: np.ndarray, jpeg_quality: int = 95) -> None:
    """float32 sRGB [0,1] (RGB) → uint8 BGR JPEG.

    검증 단계 속도 우선. q=95는 시각적 무손실에 근접 (4K PNG 1-3MB → JPEG 200-500KB).
    """
    arr = (np.clip(img_srgb, 0.0, 1.0) * 255).astype(np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])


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
# anchor_match diagnostic recompute
# ---------------------------------------------------------------------------


def _compute_anchor_match_diag(
    fg_anchors: FgAnchors,
    bg_anchors: BgAnchors,
    preset: AnchorMatchPreset,
) -> tuple[float, float, float, float]:
    """(target_white, target_black, gamma_target, gamma_applied) 재계산.

    apply_anchor_match 내부 식과 동일. 진단 노출용 (CompositeDiag/CSV).
    match_mid==0 일 때 gamma는 (1.0, 1.0) identity.
    """
    tw = (1.0 - preset.match_white) * fg_anchors.L_white + preset.match_white * bg_anchors.L_white
    tb = (1.0 - preset.match_black) * fg_anchors.L_black + preset.match_black * bg_anchors.L_black

    if preset.match_mid <= 0.0:
        return tw, tb, 1.0, 1.0

    eps = 1e-6
    fg_range = max(fg_anchors.L_white - fg_anchors.L_black, eps)
    target_range = max(tw - tb, eps)
    fg_mid_norm = (fg_anchors.L_mid - fg_anchors.L_black) / fg_range
    bg_mid_norm = (bg_anchors.L_mid - tb) / target_range
    fg_m = float(np.clip(fg_mid_norm, eps, 1.0 - eps))
    bg_m = float(np.clip(bg_mid_norm, eps, 1.0 - eps))
    gamma_target = float(np.clip(np.log(bg_m) / np.log(fg_m), GAMMA_MIN, GAMMA_MAX))
    gamma_applied = 1.0 + (gamma_target - 1.0) * preset.match_mid
    return tw, tb, gamma_target, gamma_applied


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def _composite(
    fg_oklab_base: np.ndarray,
    alpha: np.ndarray,
    bg_srgb: np.ndarray,
    fg_an: FgColorAnalysis,
    bg_an: BgColorAnalysis,
    fg_anchors: FgAnchors,
    bg_anchors: BgAnchors,
    anchor_preset: AnchorMatchPreset,
    cfg: StrengthConfig,
    cast_weight_label: float,
) -> tuple[np.ndarray, CompositeDiag]:
    """anchor_match → cast_match → straight alpha-over.

    합성 결과 + 측정/시간 진단(`CompositeDiag`)을 함께 반환.

    Note:
        srgb_to_oklab은 호출자가 FG 루프 진입 시 1회 처리. fg_oklab_base는
        호출 사이 비파괴 보존.
    """
    timings: dict[str, float] = {}
    # CSV/Done 누계 컬럼 호환성 — srgb_to_oklab은 본 함수 밖에서 처리됨.
    timings["srgb_to_oklab"] = 0.0

    # apply_anchor_match가 새 배열을 반환하지만 base 보호를 위해 명시적 copy.
    fg_oklab = fg_oklab_base.copy()

    t0 = time.perf_counter()
    fg_oklab = apply_anchor_match(fg_oklab, fg_anchors, bg_anchors, anchor_preset)
    timings["anchor_match"] = time.perf_counter() - t0

    # v2: cast 입력을 white anchor + image-wide 가중으로 결정 (cast_resolver helper).
    cast_a_used, cast_b_used = derive_bg_cast_for_match(
        bg_anchors=bg_anchors, bg_an=bg_an, weight_label=cast_weight_label,
    )
    cm_preset = CastMatchPreset(
        a=cast_a_used,
        b=cast_b_used,
        strength_shadow=cfg.shadow,
        strength_midtone=cfg.midtone,
        strength_highlight=cfg.highlight,
    )

    # cast a/b 적용량 측정 — apply_cast_match 호출 직전/직후 a,b 채널 비교.
    # 4K에서 약 100MB float32 copy 발생, 한 합성 동안만 유지 (GC 자동).
    t0 = time.perf_counter()
    a_before = fg_oklab[..., 1].copy()
    b_before = fg_oklab[..., 2].copy()
    fg_oklab = apply_cast_match(fg_oklab, cm_preset, alpha=alpha)
    delta_a = fg_oklab[..., 1] - a_before
    delta_b = fg_oklab[..., 2] - b_before
    timings["cast_match"] = time.perf_counter() - t0

    # Alpha 가중 평균 (alpha=0 영역은 cast_match에서 자동 0 처리되어 weight도 0)
    total_w = float(alpha.sum())
    if total_w > 0:
        eff_cast_a_mean = float((delta_a * alpha).sum() / total_w)
        eff_cast_b_mean = float((delta_b * alpha).sum() / total_w)
    else:
        eff_cast_a_mean = 0.0
        eff_cast_b_mean = 0.0

    # Max: alpha > 0.01 영역에서 절대값 최대 (부호 보존)
    mask = alpha > 0.01
    if mask.any():
        da_m = delta_a[mask]
        db_m = delta_b[mask]
        eff_cast_a_max = float(da_m.flat[int(np.argmax(np.abs(da_m)))])
        eff_cast_b_max = float(db_m.flat[int(np.argmax(np.abs(db_m)))])
    else:
        eff_cast_a_max = 0.0
        eff_cast_b_max = 0.0

    # 출력 L 통계 — Oklab L 기준 (post anchor+cast, pre srgb conversion)
    L_post = fg_oklab[..., 0]
    if mask.any():
        L_vals = L_post[mask]
        out_L_min = float(L_vals.min())
        out_L_max = float(L_vals.max())
        clipped_ratio = float(((L_vals <= 0.0) | (L_vals >= 1.0)).sum() / mask.sum())
    else:
        out_L_min = 0.0
        out_L_max = 0.0
        clipped_ratio = 0.0

    t0 = time.perf_counter()
    fg_srgb_out = oklab_to_srgb(fg_oklab)
    timings["oklab_to_srgb"] = time.perf_counter() - t0

    # FG/BG 해상도 다르면 BG를 FG에 맞춰 리사이즈
    t0 = time.perf_counter()
    if bg_srgb.shape[:2] != fg_srgb_out.shape[:2]:
        bg_resized = cv2.resize(
            bg_srgb,
            (fg_srgb_out.shape[1], fg_srgb_out.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    else:
        bg_resized = bg_srgb
    timings["bg_resize"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    a3 = alpha[..., None]
    composite = fg_srgb_out * a3 + bg_resized * (1.0 - a3)
    composite = np.clip(composite, 0.0, 1.0)
    timings["alpha_over"] = time.perf_counter() - t0

    # anchor_match 진단 재계산 (apply_anchor_match 내부와 동일 식)
    target_white, target_black, gamma_target, gamma_applied = _compute_anchor_match_diag(
        fg_anchors, bg_anchors, anchor_preset,
    )

    diag = CompositeDiag(
        fg_L_mid=fg_anchors.L_mid,
        fg_L_black=fg_anchors.L_black,
        fg_L_white=fg_anchors.L_white,
        bg_L_mid=bg_anchors.L_mid,
        bg_white_pct=bg_an.L_white,
        bg_black_pct=bg_an.L_black,
        bg_white_diffuse=bg_anchors.L_white,
        bg_black=bg_anchors.L_black,
        bg_white_source=bg_anchors.white_source,
        bg_black_source=bg_anchors.black_source,
        match_white=anchor_preset.match_white,
        match_black=anchor_preset.match_black,
        match_mid=anchor_preset.match_mid,
        target_white=target_white,
        target_black=target_black,
        gamma_target=gamma_target,
        gamma_applied=gamma_applied,
        cast_a_image_wide=float(bg_an.cast_a),
        cast_b_image_wide=float(bg_an.cast_b),
        cast_a_anchor=float(bg_anchors.white_a),
        cast_b_anchor=float(bg_anchors.white_b),
        cast_weight_label=cast_weight_label,
        cast_a_used=cast_a_used,
        cast_b_used=cast_b_used,
        eff_cast_a_mean=eff_cast_a_mean,
        eff_cast_b_mean=eff_cast_b_mean,
        eff_cast_a_max=eff_cast_a_max,
        eff_cast_b_max=eff_cast_b_max,
        out_L_min=out_L_min,
        out_L_max=out_L_max,
        clipped_ratio=clipped_ratio,
        timings=timings,
    )
    return composite, diag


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
# CSV
# ---------------------------------------------------------------------------


_CSV_HEADER = [
    # 식별
    "fg_stem", "bg_stem", "strength_label",
    # FG anchor 입력 (resolver 결과)
    "fg_L_mid", "fg_L_black", "fg_L_white",
    # BG anchor 진단 (percentile + diffuse + source)
    "bg_L_mid", "bg_white_pct", "bg_black_pct",
    "bg_white_diffuse", "bg_black",
    "bg_white_source", "bg_black_source",
    # anchor_match preset
    "match_white", "match_black", "match_mid",
    # anchor_match 계산 결과
    "target_white", "target_black",
    "gamma_target", "gamma_applied",
    # cast_match 입력 결정 (v2: white anchor + image-wide 가중)
    "bg_cast_a_image_wide", "bg_cast_b_image_wide",
    "bg_cast_a_anchor", "bg_cast_b_anchor",
    "cast_weight_label",
    "cast_a_used", "cast_b_used",
    "strength_shadow", "strength_midtone", "strength_highlight",
    # cast_match 적용량
    "eff_cast_a_mean", "eff_cast_b_mean", "eff_cast_a_max", "eff_cast_b_max",
    # 출력 통계
    "out_L_min", "out_L_max", "clipped_ratio",
    # 시간
    "t_srgb_to_oklab", "t_anchor_match", "t_cast_match", "t_oklab_to_srgb",
    "t_bg_resize", "t_alpha_over", "t_jpeg_save", "t_pair_total",
]


def _csv_row(
    fg_stem: str,
    bg_stem: str,
    cfg: StrengthConfig,
    diag: CompositeDiag,
) -> list[str]:
    """diag → CSV row (`_CSV_HEADER`와 1:1 대응, 측정값 6자리 / 시간 4자리)."""
    t = diag.timings
    pair_total = sum(t.values())

    def f6(x: float) -> str:
        return f"{x:.6f}"

    def f4(x: float) -> str:
        return f"{x:.4f}"

    return [
        fg_stem, bg_stem, cfg.label,
        f6(diag.fg_L_mid), f6(diag.fg_L_black), f6(diag.fg_L_white),
        f6(diag.bg_L_mid), f6(diag.bg_white_pct), f6(diag.bg_black_pct),
        f6(diag.bg_white_diffuse), f6(diag.bg_black),
        diag.bg_white_source, diag.bg_black_source,
        f6(diag.match_white), f6(diag.match_black), f6(diag.match_mid),
        f6(diag.target_white), f6(diag.target_black),
        f6(diag.gamma_target), f6(diag.gamma_applied),
        f6(diag.cast_a_image_wide), f6(diag.cast_b_image_wide),
        f6(diag.cast_a_anchor), f6(diag.cast_b_anchor),
        f6(diag.cast_weight_label),
        f6(diag.cast_a_used), f6(diag.cast_b_used),
        f6(cfg.shadow), f6(cfg.midtone), f6(cfg.highlight),
        f6(diag.eff_cast_a_mean), f6(diag.eff_cast_b_mean),
        f6(diag.eff_cast_a_max), f6(diag.eff_cast_b_max),
        f6(diag.out_L_min), f6(diag.out_L_max), f6(diag.clipped_ratio),
        f4(t.get("srgb_to_oklab", 0.0)), f4(t.get("anchor_match", 0.0)),
        f4(t.get("cast_match", 0.0)), f4(t.get("oklab_to_srgb", 0.0)),
        f4(t.get("bg_resize", 0.0)), f4(t.get("alpha_over", 0.0)),
        f4(t.get("jpeg_save", 0.0)), f4(pair_total),
    ]


# ---------------------------------------------------------------------------
# BG preset path lookup
# ---------------------------------------------------------------------------


def _bg_preset_path(bg_preset_dir: Path | None, bg_path: Path) -> Path | None:
    """BG 파일에 대응하는 preset JSON path. 없거나 dir 미지정이면 None."""
    if bg_preset_dir is None:
        return None
    candidate = bg_preset_dir / f"{bg_path.stem}.json"
    return candidate if candidate.exists() else None


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def _process(args: argparse.Namespace) -> int:
    bg_dir = Path(args.bg_dir)
    fg_dir = Path(args.fg_dir)
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    bg_preset_dir = Path(args.bg_preset_dir) if args.bg_preset_dir else None

    # 출력 폴더 = run_{timestamp}[_run-name].
    # --run-name 미지정 시 timestamp만, 지정 시 timestamp 뒤에 결합 (정렬 보존 + 라벨).
    timestamp = datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
    run_name = f"{timestamp}_{args.run_name}" if args.run_name else timestamp
    run_dir = output_dir / run_name
    individual_dir = run_dir / "individual"
    grid_dir = run_dir / "grid"
    for d in (individual_dir, grid_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    bg_paths = _enumerate_images(bg_dir)
    fg_paths = _enumerate_images(fg_dir)

    bg_filter = (args.bg_filter or "").lower().strip()
    fg_filter = (args.fg_filter or "").lower().strip()
    if bg_filter:
        before = len(bg_paths)
        bg_paths = [p for p in bg_paths if bg_filter in p.name.lower()]
        print(f"BG filter '{args.bg_filter}': {len(bg_paths)}/{before} matched")
        if not bg_paths:
            print(f"ERROR: --bg-filter {args.bg_filter!r} matched 0 BGs in {bg_dir}")
            return 2
    if fg_filter:
        before = len(fg_paths)
        fg_paths = [p for p in fg_paths if fg_filter in p.name.lower()]
        print(f"FG filter '{args.fg_filter}': {len(fg_paths)}/{before} matched")
        if not fg_paths:
            print(f"ERROR: --fg-filter {args.fg_filter!r} matched 0 FGs in {fg_dir}")
            return 2

    print(f"BGs: {len(bg_paths)}  FGs: {len(fg_paths)}")
    if not bg_paths or not fg_paths:
        print("Nothing to process (empty BG or FG directory).")
        return 0

    configs = _STRENGTH_GRID if args.strength_grid else [_DEFAULT]
    anchor_preset = AnchorMatchPreset(
        match_white=args.match_white,
        match_black=args.match_black,
        match_mid=args.match_mid,
    )
    print(f"Strength configs: {[c.label for c in configs]}")
    print(
        f"AnchorMatchPreset: match_white={anchor_preset.match_white:.2f}  "
        f"match_black={anchor_preset.match_black:.2f}  "
        f"match_mid={anchor_preset.match_mid:.2f}"
    )
    print(f"cast_weight_label: {args.cast_weight_label:.2f}")
    if bg_preset_dir is not None:
        print(f"BG preset dir: {bg_preset_dir}")

    # BG 분석/anchor 캐시 (BG당 1회)
    bg_cache: dict[str, tuple[np.ndarray, BgColorAnalysis, BgAnchors]] = {}

    # Lazy BiRefNet 인스턴스
    matter: BiRefNetMatter | None = None

    # 시간 누계 (Done. 요약용)
    totals_matting = 0.0
    matting_misses = 0
    totals_bg_analyze = 0.0    # analyze_bg + bg srgb_to_oklab + resolve_bg_anchors
    totals_fg_analyze = 0.0
    totals_fg_oklab = 0.0      # FG-level srgb_to_oklab (BG 루프 밖)
    totals_composite = 0.0     # composite per-step 합 (jpeg_save 제외)
    totals_jpeg_save = 0.0

    csv_path = run_dir / "log.csv"
    csv_file = csv_path.open("w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(_CSV_HEADER)

    t_start = time.time()
    try:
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
                t0 = time.perf_counter()
                alpha = matter.extract(fg_uint8, threshold=0.0, refine=True)
                totals_matting += time.perf_counter() - t0
                matting_misses += 1
                _save_alpha_cache(alpha_cache_path, alpha)
                print(f"  alpha: cache miss → saved {alpha_cache_path.name}")

            t0 = time.perf_counter()
            fg_an = analyze_fg(fg_srgb, alpha)
            fg_anchors = resolve_fg_anchors(fg_an)
            totals_fg_analyze += time.perf_counter() - t0
            print(
                f"  fg.L_mid={fg_anchors.L_mid:.3f}  "
                f"fg.range=[{fg_anchors.L_black:.3f}, {fg_anchors.L_white:.3f}]  "
                f"source={fg_anchors.source}"
            )

            # FG oklab 1회 변환 (BG 루프 밖 — log_02 분석상 srgb_to_oklab가
            # 합성 시간의 ~33%, 같은 FG에 대해 BG 수만큼 반복하던 비용 제거).
            t0 = time.perf_counter()
            fg_oklab_base = srgb_to_oklab(fg_srgb)
            fg_oklab_dt = time.perf_counter() - t0
            totals_fg_oklab += fg_oklab_dt
            print(f"  [fg oklab convert] {fg_oklab_dt:.3f}s")

            for bg_idx, bg_path in enumerate(bg_paths, start=1):
                cache_key = bg_path.name
                if cache_key not in bg_cache:
                    bg_srgb = _load_srgb(bg_path)
                    t0 = time.perf_counter()
                    bg_an = analyze_bg(bg_srgb)
                    # resolver는 oklab 채널 필요 → 별도 변환 (BG당 1회만)
                    bg_oklab = srgb_to_oklab(bg_srgb)
                    bg_anchors = resolve_bg_anchors(
                        bg_oklab, bg_an,
                        preset_path=_bg_preset_path(bg_preset_dir, bg_path),
                    )
                    totals_bg_analyze += time.perf_counter() - t0
                    bg_cache[cache_key] = (bg_srgb, bg_an, bg_anchors)
                bg_srgb, bg_an, bg_anchors = bg_cache[cache_key]
                print(f"  [BG {bg_idx}/{len(bg_paths)}] {bg_path.name}")
                print(
                    f"    bg.L_mid={bg_anchors.L_mid:.3f}  "
                    f"bg.cast=({bg_an.cast_a:+.3f}, {bg_an.cast_b:+.3f})"
                )
                print(
                    f"    bg.white={bg_anchors.L_white:.3f}({bg_anchors.white_source})  "
                    f"bg.black={bg_anchors.L_black:.3f}({bg_anchors.black_source})"
                )

                grid_panels: list[tuple[str, np.ndarray]] = []
                for cfg_idx, cfg in enumerate(configs):
                    composite, diag = _composite(
                        fg_oklab_base, alpha, bg_srgb,
                        fg_an, bg_an,
                        fg_anchors, bg_anchors, anchor_preset,
                        cfg,
                        args.cast_weight_label,
                    )
                    out_name = f"{fg_path.stem}__{bg_path.stem}__{cfg.filename_tag}.jpg"
                    t0 = time.perf_counter()
                    _save_srgb(individual_dir / out_name, composite)
                    diag.timings["jpeg_save"] = time.perf_counter() - t0

                    # 누계
                    for step, dt in diag.timings.items():
                        if step == "jpeg_save":
                            totals_jpeg_save += dt
                        else:
                            totals_composite += dt

                    # 콘솔 진단 — strength-grid 모드에서는 cfg 라벨 prefix
                    if len(configs) > 1:
                        print(f"    [{cfg.label}]")
                    print(
                        f"    tone: target=[{diag.target_black:.3f}, {diag.target_white:.3f}]  "
                        f"gamma_target={diag.gamma_target:.3f}  "
                        f"gamma_applied={diag.gamma_applied:.3f}"
                    )
                    print(
                        f"    cast: a_mean={diag.eff_cast_a_mean:+.3f} "
                        f"a_max={diag.eff_cast_a_max:+.3f}  "
                        f"b_mean={diag.eff_cast_b_mean:+.3f} "
                        f"b_max={diag.eff_cast_b_max:+.3f}"
                    )
                    print(
                        f"    out:  L.range=[{diag.out_L_min:.3f}, {diag.out_L_max:.3f}]  "
                        f"clipped={diag.clipped_ratio * 100:.3f}%"
                    )

                    # 첫 BG×FG×first cfg: 단계별 timing detail.
                    if fg_idx == 1 and bg_idx == 1 and cfg_idx == 0:
                        t = diag.timings
                        pair_total = sum(t.values())
                        print(
                            f"    [timing] srgb_to_oklab={t['srgb_to_oklab']:.3f}s  "
                            f"anchor={t['anchor_match']:.3f}s  "
                            f"cast={t['cast_match']:.3f}s  "
                            f"oklab_to_srgb={t['oklab_to_srgb']:.3f}s"
                        )
                        print(
                            f"             bg_resize={t['bg_resize']:.3f}s  "
                            f"alpha_over={t['alpha_over']:.3f}s  "
                            f"jpeg_save={t['jpeg_save']:.3f}s"
                        )
                        print(f"             total={pair_total:.3f}s")

                    csv_writer.writerow(_csv_row(fg_path.stem, bg_path.stem, cfg, diag))
                    grid_panels.append((cfg.label, composite))

                if args.strength_grid:
                    grid_img = _hconcat_grid(grid_panels)
                    grid_name = f"{fg_path.stem}__{bg_path.stem}__grid.jpg"
                    cv2.imwrite(
                        str(grid_dir / grid_name),
                        grid_img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95],
                    )
    finally:
        csv_file.close()

    elapsed = time.time() - t_start
    n_pairs = len(bg_paths) * len(fg_paths)
    print(
        f"\nDone. {n_pairs} (BG × FG) pairs × {len(configs)} configs in {elapsed:.1f}s"
    )
    print(f"  matting:         {totals_matting:6.1f}s   (FG miss {matting_misses})")
    print(f"  bg_analyze:      {totals_bg_analyze:6.1f}s   ({len(bg_paths)} BG, incl. resolve)")
    print(f"  fg_analyze:      {totals_fg_analyze:6.1f}s   ({len(fg_paths)} FG, incl. resolve)")
    print(f"  fg_oklab convert:{totals_fg_oklab:6.1f}s   (FG-level, BG 루프 밖)")
    print(f"  composite total: {totals_composite:6.1f}s   (per-step → log.csv)")
    print(f"  jpeg_save:       {totals_jpeg_save:6.1f}s")
    print(f"Output: {run_dir}")
    print(f"Log:    {csv_path}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Phase 2 (anchor_match + cast_match) preview generator",
    )
    p.add_argument("--bg-dir", type=Path, required=True, help="BG 이미지 디렉토리")
    p.add_argument("--fg-dir", type=Path, default=Path("data/fg_samples"))
    p.add_argument("--output-dir", type=Path, default=Path("output/phase2_preview"))
    p.add_argument("--cache-dir", type=Path, default=Path(".cache/alpha"))
    p.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="출력 서브폴더 이름. 미지정 시 timestamp 자동 (run_YYYY-MM-DD_HH-MM-SS).",
    )
    p.add_argument(
        "--bg-preset-dir",
        type=Path,
        default=None,
        help="BG preset JSON 디렉토리. BG 파일명 stem과 매칭 ({stem}.json). "
        "미지정 또는 미매칭 시 fallback estimator 사용.",
    )
    p.add_argument(
        "--strength-grid",
        action="store_true",
        help="cast_match strength config 4종 매트릭스 생성. 기본은 default 1종만.",
    )
    p.add_argument(
        "--match-white",
        type=float,
        default=0.65,
        help="AnchorMatchPreset.match_white (default 0.65)",
    )
    p.add_argument(
        "--match-black",
        type=float,
        default=0.85,
        help="AnchorMatchPreset.match_black (default 0.85)",
    )
    p.add_argument(
        "--match-mid",
        type=float,
        default=0.0,
        help="AnchorMatchPreset.match_mid (default 0.0, off)",
    )
    p.add_argument(
        "--cast-weight-label",
        type=float,
        default=0.7,
        help="derive_bg_cast_for_match weight_label (default 0.7). "
        "0.0=image-wide만 (v1 동작), 1.0=white anchor만.",
    )
    p.add_argument(
        "--matting-resolution",
        type=int,
        default=2048,
        help="BiRefNet 추론 해상도 (default 2048)",
    )
    p.add_argument(
        "--bg-filter",
        type=str,
        default=None,
        help="BG 파일명 substring 필터 (대소문자 무시). 예: 'dining' → "
        "'modern-dining-room-...' 매칭. 미지정 시 전체 BG 처리.",
    )
    p.add_argument(
        "--fg-filter",
        type=str,
        default=None,
        help="FG 파일명 substring 필터 (대소문자 무시). 미지정 시 전체 FG 처리.",
    )
    args = p.parse_args()
    return _process(args)


if __name__ == "__main__":
    sys.exit(main())
