"""tools/preview_phase3.py — Phase 3+4 (Stage 2 compositing) 시각 검증 스크립트.

목적:
- Phase 3+4 변경 (Linear RGB Stage 2, restore_edge_color, premul, compose_over,
  light_wrap, edge_blend) 결과의 시각/수치 검증
- BG × FG 매트릭스 합성 + 단계별 timing + edge metric CSV
- CLI로 EdgeColorRestorePreset / LightWrapPreset / EdgeBlendPreset 조정

사용법:
    python tools/preview_phase3.py --bg-dir data/bg_candidates
    python tools/preview_phase3.py --bg-dir data/bg_candidates --unmix-blend 0.5 \
        --booth-bg 0.18 0.18 0.18

본 스크립트는 MVP — 단일 config 합성 + 진단 CSV. Sweep / presets.json 출력은
후속 단계 (명세 §11.8).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# 스크립트 직접 실행 시 (`python tools/preview_phase3.py`) repo root가
# sys.path에 없어 `tools.preview_phase2` import 실패 — 명시적으로 추가.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from compositing_proto.core.anchor_match import (  # noqa: E402
    AnchorMatchPreset,
    BgAnchors,
    FgAnchors,
    apply_anchor_match,
)
from compositing_proto.core.cast_match import CastMatchPreset, apply_cast_match
from compositing_proto.core.color_analysis import (
    BgColorAnalysis,
    FgColorAnalysis,
    analyze_bg,
    analyze_fg,
)
from compositing_proto.core.colorspace import (
    linear_to_srgb,
    oklab_to_linear,
    srgb_to_linear,
    srgb_to_oklab,
)
from compositing_proto.core.compositor import (
    CompositePreset,
    CompositingInput,
    CompositingPipeline,
)
from compositing_proto.core.edge_processing import (
    EPS_ALPHA,
    SOLID_ALPHA_THRESHOLD,
    EdgeBlendPreset,
    EdgeColorRestorePreset,
    LightWrapPreset,
    OuterHaloPreset,
    compose_over,
    edge_blend,
    light_wrap,
    outer_halo,
    restore_edge_color,
)
from compositing_proto.core.layout import LayoutPreset
from compositing_proto.matting.birefnet_matting import BiRefNetMatter
from compositing_proto.preset.bg_anchor_resolver import resolve_bg_anchors
from compositing_proto.preset.cast_resolver import derive_bg_cast_for_match
from compositing_proto.preset.fg_anchor_resolver import resolve_fg_anchors

# Phase 2 헬퍼 재사용 (alpha cache, I/O, 라벨링, anchor match diag)
from tools.preview_phase2 import (  # noqa: E402  (Phase 2 helpers)
    _DEFAULT,
    _STRENGTH_GRID,
    StrengthConfig,
    _bg_preset_path,
    _cache_path,
    _compute_anchor_match_diag,
    _enumerate_images,
    _load_alpha_cache,
    _load_srgb,
    _save_alpha_cache,
    _save_srgb,
)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


@dataclass
class Phase3Diag:
    """한 (FG × BG × cfg) Phase 3+4 합성의 진단 결과."""

    # Stage 1 — Phase 2와 동일 진단
    fg_L_mid: float
    fg_L_black: float
    fg_L_white: float
    bg_L_mid: float
    bg_white_pct: float
    bg_black_pct: float
    bg_white_diffuse: float
    bg_black: float
    bg_white_source: str
    bg_black_source: str
    match_white: float
    match_black: float
    match_mid: float
    target_white: float
    target_black: float
    gamma_target: float
    gamma_applied: float
    cast_a_image_wide: float
    cast_b_image_wide: float
    cast_a_anchor: float
    cast_b_anchor: float
    cast_weight_label: float
    cast_a_used: float
    cast_b_used: float
    eff_cast_a_mean: float
    eff_cast_b_mean: float
    eff_cast_a_max: float
    eff_cast_b_max: float

    # Stage 2 — 신규 진단 (엣지 영역만 집계)
    edge_pixel_count: int                  # 1e-4 ≤ alpha < 0.9 픽셀 수
    restore_color_shift_mean: float        # |fg_lin_clean - fg_lin| Linear 평균
    restore_color_shift_max: float         # 같은 metric의 max
    thin_region_pixel_ratio: float         # thin region / 전체 alpha>0 비율 (unmix>0일 때만)

    # light_wrap (fix 후 erode-based — 매트 안쪽 띠)
    light_wrap_active_pixel_ratio: float   # wrap_band > 0 (안쪽 띠) 비율
    light_wrap_color_shift_mean: float     # |after_wrap - before_wrap| Linear 평균

    # outer_halo (fix 신설 — default OFF)
    halo_active_pixel_ratio: float         # halo_band > 0 (바깥 띠) 비율
    halo_color_shift_mean: float           # |after_halo - before_halo| Linear 평균

    edge_blend_alpha_shift_mean: float     # |alpha_blended - alpha_input| 띠 평균

    # 단계별 시간 (sec)
    timings: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def _build_composite_preset(
    anchor_preset: AnchorMatchPreset,
    cm_preset: CastMatchPreset,
    edge_restore_preset: EdgeColorRestorePreset,
    light_wrap_preset: LightWrapPreset,
    outer_halo_preset: OuterHaloPreset,
    edge_blend_preset: EdgeBlendPreset,
) -> CompositePreset:
    """preview CLI args에서 산출된 sub-preset들을 CompositePreset으로 묶는다.

    canvas_fit="fg_stretch" 사용 — BG는 compositor 내부 layout이 Linear 도메인에서
    INTER_AREA로 resize. v1.6 baseline preview_phase3._composite() 동작 보존
    (LUT 왕복 회피, fix #1).
    layout transform은 default identity (translate=(0,0), scale=1.0).
    degrain, defocus는 default placeholder identity.
    """
    return CompositePreset(
        tone=anchor_preset,
        cast=cm_preset,
        layout=LayoutPreset(canvas_fit="fg_stretch"),
        edge_restore=edge_restore_preset,
        light_wrap=light_wrap_preset,
        outer_halo=outer_halo_preset,
        edge_blend=edge_blend_preset,
    )


def _composite_phase3(
    fg_oklab_base: np.ndarray,
    fg_srgb: np.ndarray,
    alpha: np.ndarray,
    bg_srgb: np.ndarray,
    fg_an: FgColorAnalysis,
    bg_an: BgColorAnalysis,
    fg_anchors: FgAnchors,
    bg_anchors: BgAnchors,
    anchor_preset: AnchorMatchPreset,
    cfg: StrengthConfig,
    cast_weight_label: float,
    edge_restore_preset: EdgeColorRestorePreset,
    light_wrap_preset: LightWrapPreset,
    outer_halo_preset: OuterHaloPreset,
    edge_blend_preset: EdgeBlendPreset,
) -> tuple[np.ndarray, np.ndarray, Phase3Diag]:
    """Stage 1 (Oklab) + Stage 2 (Linear RGB premul) → sRGB 출력 + alpha.

    Phase 7 refactor: 본격 합성은 CompositingPipeline.run() 한 번 호출.
    Phase3Diag intra-stage metric (restore/wrap/halo color shift)는 Stage 2
    chain을 진단 목적으로 한 번 더 실행하여 산출 (preview-only overhead).

    BG는 사전에 FG resolution으로 linear-domain INTER_AREA resize 후 sRGB로
    변환해 compositor에 전달한다. 이를 통해 layout이 identity skip path를
    타게 되어 v1.6 default 시나리오 (fg.shape == bg.shape)와 일치한다.
    """
    timings: dict[str, float] = {}

    # ── Cast preset (preview's bg_cast resolver를 통해 결정) ────────────────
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

    # ── Effective cast 측정 진단: anchor_match + cast_match만 적용 ──────────
    t0 = time.perf_counter()
    fg_oklab_diag = apply_anchor_match(
        fg_oklab_base, fg_anchors, bg_anchors, anchor_preset
    )
    timings["anchor_match"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    a_before = fg_oklab_diag[..., 1].copy()
    b_before = fg_oklab_diag[..., 2].copy()
    fg_oklab_diag = apply_cast_match(fg_oklab_diag, cm_preset, alpha=alpha)
    delta_a = fg_oklab_diag[..., 1] - a_before
    delta_b = fg_oklab_diag[..., 2] - b_before
    timings["cast_match"] = time.perf_counter() - t0

    total_w = float(alpha.sum())
    if total_w > 0:
        eff_cast_a_mean = float((delta_a * alpha).sum() / total_w)
        eff_cast_b_mean = float((delta_b * alpha).sum() / total_w)
    else:
        eff_cast_a_mean = 0.0
        eff_cast_b_mean = 0.0
    mask_alpha = alpha > 0.01
    if mask_alpha.any():
        da_m = delta_a[mask_alpha]
        db_m = delta_b[mask_alpha]
        eff_cast_a_max = float(da_m.flat[int(np.argmax(np.abs(da_m)))])
        eff_cast_b_max = float(db_m.flat[int(np.argmax(np.abs(db_m)))])
    else:
        eff_cast_a_max = 0.0
        eff_cast_b_max = 0.0

    # ── 합성 본체: CompositingPipeline.run() ────────────────────────────────
    # BG는 native sRGB 그대로 전달. compositor 내부 layout이 canvas_fit=
    # "fg_stretch"로 Linear domain INTER_AREA resize 처리 (LUT 왕복 회피).
    composite_preset = _build_composite_preset(
        anchor_preset, cm_preset,
        edge_restore_preset, light_wrap_preset,
        outer_halo_preset, edge_blend_preset,
    )
    pipeline = CompositingPipeline(composite_preset)
    pipeline_input = CompositingInput(
        fg=fg_srgb,
        bg=bg_srgb,
        alpha=alpha,
        fg_analysis=fg_an,
        bg_analysis=bg_an,
        fg_anchors=fg_anchors,
        bg_anchors=bg_anchors,
        cast_a_override=cast_a_used,
        cast_b_override=cast_b_used,
    )
    t0 = time.perf_counter()
    output = pipeline.run(pipeline_input)
    out_srgb = output.rgb
    alpha_out = output.alpha
    pipeline_dt = time.perf_counter() - t0
    timings["color_space"] = 0.0  # compositor 내부에서 처리

    # ── 진단용 Stage 2 chain (intra-stage color shift 측정) ─────────────────
    # compositor가 노출하지 않는 step별 intermediates를 별도 계산. 결과는
    # production composite과 동일하므로 Phase3Diag만 수집하고 폐기.
    t0 = time.perf_counter()
    fg_lin = oklab_to_linear(fg_oklab_diag)
    # 진단용 BG: compositor의 layout과 동일하게 Linear domain INTER_AREA stretch.
    bg_lin_full = srgb_to_linear(bg_srgb)
    if bg_lin_full.shape[:2] != fg_lin.shape[:2]:
        bg_lin = cv2.resize(
            bg_lin_full,
            (fg_lin.shape[1], fg_lin.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    else:
        bg_lin = bg_lin_full
    timings["restore_edge"] = 0.0  # 분리 측정은 진단용으로 재계산
    fg_lin_clean = restore_edge_color(fg_lin, alpha, edge_restore_preset)
    timings["restore_edge"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    fg_premul = fg_lin_clean * alpha[..., None]
    composite_after_compose = compose_over(fg_premul, bg_lin, alpha)
    timings["compose"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    composite_after_wrap = light_wrap(
        composite_after_compose, bg_lin, alpha, light_wrap_preset
    )
    timings["light_wrap"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    composite_after_halo = outer_halo(
        composite_after_wrap, bg_lin, alpha, outer_halo_preset
    )
    timings["outer_halo"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    _composite_blended, _alpha_blended = edge_blend(
        composite_after_halo, alpha, edge_blend_preset
    )
    timings["edge_blend"] = time.perf_counter() - t0

    # linear_to_srgb 진단 시간은 pipeline 내부에 포함되어 분리 측정 불가 →
    # 0으로 기록하고 pipeline 총 시간에서 차감해 표시한다.
    timings["linear_to_srgb"] = max(
        0.0,
        pipeline_dt
        - (
            timings["restore_edge"]
            + timings["compose"]
            + timings["light_wrap"]
            + timings["outer_halo"]
            + timings["edge_blend"]
        ),
    )

    # ── Stage 2 진단 메트릭 (엣지 영역만 집계) ──────────────────────────────
    edge_mask = (alpha > EPS_ALPHA) & (alpha < SOLID_ALPHA_THRESHOLD)
    edge_count = int(edge_mask.sum())

    if edge_count > 0:
        diff_restore = np.abs(fg_lin_clean - fg_lin)[edge_mask]
        restore_shift_mean = float(diff_restore.mean())
        restore_shift_max = float(diff_restore.max())
    else:
        restore_shift_mean = 0.0
        restore_shift_max = 0.0

    # Thin region ratio (unmix_blend > 0일 때만 의미 있음)
    if edge_restore_preset.unmix_blend > 0.0:
        binary_alpha = (alpha > 0.5).astype(np.uint8)
        thickness = cv2.distanceTransform(binary_alpha, cv2.DIST_L2, 5)
        thin_mask = (alpha > 0.0) & (
            thickness < edge_restore_preset.thin_region_threshold_px
        )
        alpha_pos = alpha > 0.0
        thin_ratio = (
            float(thin_mask.sum() / max(int(alpha_pos.sum()), 1))
            if alpha_pos.any() else 0.0
        )
    else:
        thin_ratio = 0.0

    # Light wrap 진단 (fix 후: erode-based, 매트 안쪽 띠)
    # 컬럼 이름 light_wrap_active_pixel_ratio는 v1.6 초기와 동일하지만
    # 의미가 변경됨 (이전: 매트 외곽 dilate 띠 → 현: 매트 안쪽 erode 띠).
    wrap_kernel = np.ones(
        (light_wrap_preset.width_px * 2 + 1, light_wrap_preset.width_px * 2 + 1),
        np.uint8,
    )
    alpha_uint8 = (alpha * 255).astype(np.uint8)
    alpha_eroded = cv2.erode(alpha_uint8, wrap_kernel, iterations=1) / 255.0
    wrap_band = np.clip(alpha - alpha_eroded, 0.0, 1.0)
    wrap_active_count = int((wrap_band > 0.0).sum())
    wrap_active_ratio = float(wrap_active_count / max(wrap_band.size, 1))
    if wrap_active_count > 0:
        wrap_diff = np.abs(composite_after_wrap - composite_after_compose)
        wrap_shift_mean = float(wrap_diff[wrap_band > 0.0].mean())
    else:
        wrap_shift_mean = 0.0

    # Outer halo 진단 (dilate-based, 매트 바깥 띠. default OFF면 0)
    halo_kernel = np.ones(
        (outer_halo_preset.width_px * 2 + 1, outer_halo_preset.width_px * 2 + 1),
        np.uint8,
    )
    alpha_dilated = cv2.dilate(alpha_uint8, halo_kernel, iterations=1) / 255.0
    halo_band = np.clip(alpha_dilated - alpha, 0.0, 1.0)
    halo_active_count = int((halo_band > 0.0).sum())
    halo_active_ratio = float(halo_active_count / max(halo_band.size, 1))
    if halo_active_count > 0 and outer_halo_preset.intensity > 0.0:
        halo_diff = np.abs(composite_after_halo - composite_after_wrap)
        halo_shift_mean = float(halo_diff[halo_band > 0.0].mean())
    else:
        halo_shift_mean = 0.0

    # Edge blend alpha shift (띠 영역만)
    inner_edge = 1.0 - np.abs(alpha * 2.0 - 1.0)
    band_mask = inner_edge > 0.01
    if band_mask.any():
        alpha_shift = np.abs(alpha_out - alpha)[band_mask]
        edge_blend_alpha_mean = float(alpha_shift.mean())
    else:
        edge_blend_alpha_mean = 0.0

    # anchor_match 재계산 진단
    target_white, target_black, gamma_target, gamma_applied = (
        _compute_anchor_match_diag(fg_anchors, bg_anchors, anchor_preset)
    )

    diag = Phase3Diag(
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
        edge_pixel_count=edge_count,
        restore_color_shift_mean=restore_shift_mean,
        restore_color_shift_max=restore_shift_max,
        thin_region_pixel_ratio=thin_ratio,
        light_wrap_active_pixel_ratio=wrap_active_ratio,
        light_wrap_color_shift_mean=wrap_shift_mean,
        halo_active_pixel_ratio=halo_active_ratio,
        halo_color_shift_mean=halo_shift_mean,
        edge_blend_alpha_shift_mean=edge_blend_alpha_mean,
        timings=timings,
    )
    return out_srgb, alpha_out, diag


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


_CSV_HEADER = [
    "fg_stem", "bg_stem", "strength_label",
    # Stage 1 — anchor/cast 진단
    "fg_L_mid", "fg_L_black", "fg_L_white",
    "bg_L_mid", "bg_white_pct", "bg_black_pct",
    "bg_white_diffuse", "bg_black",
    "bg_white_source", "bg_black_source",
    "match_white", "match_black", "match_mid",
    "target_white", "target_black",
    "gamma_target", "gamma_applied",
    "bg_cast_a_image_wide", "bg_cast_b_image_wide",
    "bg_cast_a_anchor", "bg_cast_b_anchor",
    "cast_weight_label",
    "cast_a_used", "cast_b_used",
    "strength_shadow", "strength_midtone", "strength_highlight",
    "eff_cast_a_mean", "eff_cast_b_mean", "eff_cast_a_max", "eff_cast_b_max",
    # Stage 2 — Phase 3+4 진단
    "edge_pixel_count",
    "restore_color_shift_mean", "restore_color_shift_max",
    "thin_region_pixel_ratio",
    "light_wrap_active_pixel_ratio", "light_wrap_color_shift_mean",
    "halo_active_pixel_ratio", "halo_color_shift_mean",
    "edge_blend_alpha_shift_mean",
    # 단계별 시간
    "t_anchor_match", "t_cast_match", "t_color_space",
    "t_restore_edge", "t_compose", "t_light_wrap", "t_outer_halo",
    "t_edge_blend", "t_linear_to_srgb", "t_jpeg_save", "t_pair_total",
]


def _csv_row(
    fg_stem: str,
    bg_stem: str,
    cfg: StrengthConfig,
    diag: Phase3Diag,
) -> list[str]:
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
        str(diag.edge_pixel_count),
        f6(diag.restore_color_shift_mean), f6(diag.restore_color_shift_max),
        f6(diag.thin_region_pixel_ratio),
        f6(diag.light_wrap_active_pixel_ratio),
        f6(diag.light_wrap_color_shift_mean),
        f6(diag.halo_active_pixel_ratio),
        f6(diag.halo_color_shift_mean),
        f6(diag.edge_blend_alpha_shift_mean),
        f4(t.get("anchor_match", 0.0)), f4(t.get("cast_match", 0.0)),
        f4(t.get("color_space", 0.0)),
        f4(t.get("restore_edge", 0.0)), f4(t.get("compose", 0.0)),
        f4(t.get("light_wrap", 0.0)), f4(t.get("outer_halo", 0.0)),
        f4(t.get("edge_blend", 0.0)),
        f4(t.get("linear_to_srgb", 0.0)), f4(t.get("jpeg_save", 0.0)),
        f4(pair_total),
    ]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def _build_edge_restore_preset(args: argparse.Namespace) -> EdgeColorRestorePreset:
    booth_bg: tuple[float, float, float] | None = None
    if args.booth_bg is not None:
        booth_bg = (float(args.booth_bg[0]), float(args.booth_bg[1]), float(args.booth_bg[2]))
    return EdgeColorRestorePreset(
        extend_radius_px=int(args.extend_radius_px),
        unmix_blend=float(args.unmix_blend),
        booth_bg_color=booth_bg,
        alpha_floor=float(args.alpha_floor),
        thin_region_threshold_px=float(args.thin_threshold),
    )


def _build_light_wrap_preset(args: argparse.Namespace) -> LightWrapPreset:
    return LightWrapPreset(
        width_px=int(args.wrap_width),
        intensity=float(args.wrap_intensity),
        screen_ratio=float(args.wrap_screen_ratio),
        chroma_damp=float(args.wrap_chroma_damp),
        light_direction=None,
    )


def _build_outer_halo_preset(args: argparse.Namespace) -> OuterHaloPreset:
    return OuterHaloPreset(
        width_px=int(args.halo_width),
        intensity=float(args.halo_intensity),
        screen_ratio=float(args.halo_screen_ratio),
        chroma_damp=float(args.halo_chroma_damp),
        light_direction=None,
    )


def _build_edge_blend_preset(args: argparse.Namespace) -> EdgeBlendPreset:
    return EdgeBlendPreset(blend_px=float(args.blend_px))


def _process(args: argparse.Namespace) -> int:
    bg_dir = Path(args.bg_dir)
    fg_dir = Path(args.fg_dir)
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    bg_preset_dir = Path(args.bg_preset_dir) if args.bg_preset_dir else None

    timestamp = datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
    run_name = f"{timestamp}_{args.run_name}" if args.run_name else timestamp
    run_dir = output_dir / run_name
    individual_dir = run_dir / "individual"
    for d in (individual_dir, cache_dir):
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
            print(f"ERROR: --bg-filter {args.bg_filter!r} matched 0 BGs")
            return 2
    if fg_filter:
        before = len(fg_paths)
        fg_paths = [p for p in fg_paths if fg_filter in p.name.lower()]
        print(f"FG filter '{args.fg_filter}': {len(fg_paths)}/{before} matched")
        if not fg_paths:
            print(f"ERROR: --fg-filter {args.fg_filter!r} matched 0 FGs")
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
    edge_restore_preset = _build_edge_restore_preset(args)
    light_wrap_preset = _build_light_wrap_preset(args)
    outer_halo_preset = _build_outer_halo_preset(args)
    edge_blend_preset = _build_edge_blend_preset(args)

    print(f"Strength configs: {[c.label for c in configs]}")
    print(
        f"AnchorMatchPreset: white={anchor_preset.match_white:.2f} "
        f"black={anchor_preset.match_black:.2f} mid={anchor_preset.match_mid:.2f}"
    )
    print(
        f"EdgeColorRestorePreset: extend_radius_px={edge_restore_preset.extend_radius_px} "
        f"unmix_blend={edge_restore_preset.unmix_blend:.2f} "
        f"booth_bg={edge_restore_preset.booth_bg_color} "
        f"alpha_floor={edge_restore_preset.alpha_floor:.2f} "
        f"thin_threshold_px={edge_restore_preset.thin_region_threshold_px:.1f}"
    )
    print(
        f"LightWrapPreset (inner band): width_px={light_wrap_preset.width_px} "
        f"intensity={light_wrap_preset.intensity:.2f} "
        f"screen_ratio={light_wrap_preset.screen_ratio:.2f} "
        f"chroma_damp={light_wrap_preset.chroma_damp:.2f}"
    )
    print(
        f"OuterHaloPreset (outer band, default OFF): width_px={outer_halo_preset.width_px} "
        f"intensity={outer_halo_preset.intensity:.2f} "
        f"screen_ratio={outer_halo_preset.screen_ratio:.2f} "
        f"chroma_damp={outer_halo_preset.chroma_damp:.2f}"
    )
    print(f"EdgeBlendPreset: blend_px={edge_blend_preset.blend_px:.2f}")
    print(f"cast_weight_label: {args.cast_weight_label:.2f}")

    # BG 분석/anchor 캐시 (BG당 1회)
    bg_cache: dict[str, tuple[np.ndarray, BgColorAnalysis, BgAnchors]] = {}
    matter: BiRefNetMatter | None = None

    totals_matting = 0.0
    matting_misses = 0
    totals_bg_analyze = 0.0
    totals_fg_analyze = 0.0
    totals_fg_oklab = 0.0
    totals_composite = 0.0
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

            alpha_cache_path = _cache_path(cache_dir, fg_path)
            alpha: np.ndarray | None = None
            if alpha_cache_path.exists():
                alpha = _load_alpha_cache(alpha_cache_path)
                print(f"  alpha: cache hit ({alpha_cache_path.name})")
                if alpha.shape != fg_srgb.shape[:2]:
                    print(
                        f"  ⚠️ cache shape {alpha.shape} ≠ FG {fg_srgb.shape[:2]}, "
                        "re-extracting"
                    )
                    alpha_cache_path.unlink()
                    alpha = None
            if alpha is None:
                if matter is None:
                    matter = BiRefNetMatter(
                        device="auto", resolution=args.matting_resolution
                    )
                fg_uint8 = (fg_srgb * 255).astype(np.uint8)
                t0 = time.perf_counter()
                alpha = matter.extract(fg_uint8, threshold=0.0)
                totals_matting += time.perf_counter() - t0
                matting_misses += 1
                _save_alpha_cache(alpha_cache_path, alpha)
                print(f"  alpha: cache miss → saved {alpha_cache_path.name}")

            t0 = time.perf_counter()
            fg_an = analyze_fg(fg_srgb, alpha)
            fg_anchors = resolve_fg_anchors(fg_an)
            totals_fg_analyze += time.perf_counter() - t0
            print(
                f"  fg.L_mid={fg_anchors.L_mid:.3f} "
                f"fg.range=[{fg_anchors.L_black:.3f}, {fg_anchors.L_white:.3f}]"
            )

            t0 = time.perf_counter()
            fg_oklab_base = srgb_to_oklab(fg_srgb)
            fg_oklab_dt = time.perf_counter() - t0
            totals_fg_oklab += fg_oklab_dt

            for bg_idx, bg_path in enumerate(bg_paths, start=1):
                cache_key = bg_path.name
                if cache_key not in bg_cache:
                    bg_srgb = _load_srgb(bg_path)
                    t0 = time.perf_counter()
                    bg_an = analyze_bg(bg_srgb)
                    bg_oklab = srgb_to_oklab(bg_srgb)
                    bg_anchors = resolve_bg_anchors(
                        bg_oklab, bg_an,
                        preset_path=_bg_preset_path(bg_preset_dir, bg_path),
                    )
                    totals_bg_analyze += time.perf_counter() - t0
                    bg_cache[cache_key] = (bg_srgb, bg_an, bg_anchors)
                bg_srgb, bg_an, bg_anchors = bg_cache[cache_key]
                print(f"  [BG {bg_idx}/{len(bg_paths)}] {bg_path.name}")

                for cfg_idx, cfg in enumerate(configs):
                    composite_srgb, _alpha_out, diag = _composite_phase3(
                        fg_oklab_base, fg_srgb, alpha, bg_srgb,
                        fg_an, bg_an,
                        fg_anchors, bg_anchors, anchor_preset,
                        cfg,
                        args.cast_weight_label,
                        edge_restore_preset, light_wrap_preset,
                        outer_halo_preset, edge_blend_preset,
                    )
                    out_name = (
                        f"{fg_path.stem}__{bg_path.stem}__{cfg.filename_tag}.jpg"
                    )
                    t0 = time.perf_counter()
                    _save_srgb(individual_dir / out_name, composite_srgb)
                    diag.timings["jpeg_save"] = time.perf_counter() - t0

                    for step, dt in diag.timings.items():
                        if step == "jpeg_save":
                            totals_jpeg_save += dt
                        else:
                            totals_composite += dt

                    if len(configs) > 1:
                        print(f"    [{cfg.label}]")
                    print(
                        f"    edge_px={diag.edge_pixel_count} "
                        f"restore_shift={diag.restore_color_shift_mean:.4f} "
                        f"(max={diag.restore_color_shift_max:.4f}) "
                        f"thin_ratio={diag.thin_region_pixel_ratio:.3f}"
                    )
                    print(
                        f"    wrap_active={diag.light_wrap_active_pixel_ratio:.3f} "
                        f"wrap_shift={diag.light_wrap_color_shift_mean:.4f} "
                        f"halo_active={diag.halo_active_pixel_ratio:.3f} "
                        f"halo_shift={diag.halo_color_shift_mean:.4f} "
                        f"alpha_shift={diag.edge_blend_alpha_shift_mean:.4f}"
                    )

                    if fg_idx == 1 and bg_idx == 1 and cfg_idx == 0:
                        t = diag.timings
                        pair_total = sum(t.values())
                        print(
                            f"    [timing] anchor={t['anchor_match']:.3f}s "
                            f"cast={t['cast_match']:.3f}s "
                            f"colorsp={t['color_space']:.3f}s"
                        )
                        print(
                            f"             restore={t['restore_edge']:.3f}s "
                            f"compose={t['compose']:.3f}s "
                            f"wrap={t['light_wrap']:.3f}s "
                            f"halo={t['outer_halo']:.3f}s "
                            f"blend={t['edge_blend']:.3f}s"
                        )
                        print(
                            f"             linear→sRGB={t['linear_to_srgb']:.3f}s "
                            f"jpeg={t['jpeg_save']:.3f}s "
                            f"total={pair_total:.3f}s"
                        )

                    csv_writer.writerow(_csv_row(fg_path.stem, bg_path.stem, cfg, diag))
    finally:
        csv_file.close()

    elapsed = time.time() - t_start
    n_pairs = len(bg_paths) * len(fg_paths)
    print(
        f"\nDone. {n_pairs} (BG × FG) pairs × {len(configs)} configs in {elapsed:.1f}s"
    )
    print(f"  matting:         {totals_matting:6.1f}s   (FG miss {matting_misses})")
    print(f"  bg_analyze:      {totals_bg_analyze:6.1f}s   ({len(bg_paths)} BG)")
    print(f"  fg_analyze:      {totals_fg_analyze:6.1f}s   ({len(fg_paths)} FG)")
    print(f"  fg_oklab convert:{totals_fg_oklab:6.1f}s")
    print(f"  composite total: {totals_composite:6.1f}s   (per-step → log.csv)")
    print(f"  jpeg_save:       {totals_jpeg_save:6.1f}s")
    print(f"Output: {run_dir}")
    print(f"Log:    {csv_path}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Phase 3+4 (Stage 2 compositing) preview generator",
    )
    p.add_argument("--bg-dir", type=Path, required=True, help="BG 이미지 디렉토리")
    p.add_argument("--fg-dir", type=Path, default=Path("data/fg_samples"))
    p.add_argument("--output-dir", type=Path, default=Path("output/phase3_preview"))
    p.add_argument("--cache-dir", type=Path, default=Path(".cache/alpha"))
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--bg-preset-dir", type=Path, default=None)
    p.add_argument(
        "--strength-grid", action="store_true",
        help="cast_match strength config 4종 매트릭스",
    )
    # Stage 1 args (preview_phase2와 동일)
    p.add_argument("--match-white", type=float, default=0.65)
    p.add_argument("--match-black", type=float, default=0.85)
    p.add_argument("--match-mid", type=float, default=0.0)
    p.add_argument("--cast-weight-label", type=float, default=0.7)
    p.add_argument("--matting-resolution", type=int, default=2048)
    p.add_argument("--bg-filter", type=str, default=None)
    p.add_argument("--fg-filter", type=str, default=None)
    # Stage 2: EdgeColorRestorePreset
    p.add_argument("--extend-radius-px", type=int, default=5)
    p.add_argument(
        "--unmix-blend", type=float, default=0.0,
        help="Unmixing 가중치 (0=v1.5 등동, >0이면 booth-bg 필요).",
    )
    p.add_argument(
        "--booth-bg", nargs=3, type=float, default=None,
        metavar=("R", "G", "B"),
        help="부스 그레이 Linear RGB (--unmix-blend > 0일 때 필수). "
        "예: --booth-bg 0.18 0.18 0.18",
    )
    p.add_argument("--alpha-floor", type=float, default=0.1)
    p.add_argument("--thin-threshold", type=float, default=2.0)
    # Stage 2: LightWrapPreset (매트 안쪽 띠)
    p.add_argument("--wrap-intensity", type=float, default=0.3)
    p.add_argument("--wrap-width", type=int, default=8)
    p.add_argument("--wrap-screen-ratio", type=float, default=0.65)
    p.add_argument("--wrap-chroma-damp", type=float, default=0.4)
    # Stage 2: OuterHaloPreset (매트 바깥 띠, default OFF)
    p.add_argument(
        "--halo-intensity", type=float, default=0.0,
        help="Outer halo 강도 (default 0.0 OFF). 컬러풀 BG에서만 의미.",
    )
    p.add_argument("--halo-width", type=int, default=8)
    p.add_argument("--halo-screen-ratio", type=float, default=0.65)
    p.add_argument("--halo-chroma-damp", type=float, default=0.40)
    # Stage 2: EdgeBlendPreset
    p.add_argument("--blend-px", type=float, default=0.8)
    args = p.parse_args()
    return _process(args)


if __name__ == "__main__":
    sys.exit(main())
