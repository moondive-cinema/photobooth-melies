"""compositor.py — v1.6 Phase 7 합성 파이프라인 오케스트레이터.

Stage 1 (Color Match, Oklab) + Stage 2 (Spatial Layout, Linear straight)
+ Stage 3 (Compositing, Linear premul) + Pre-Stage Degrain + Intra-stage Defocus.

Post-processing (skin_beautify, look, effects, grain)은 본 모듈 외부 chain으로
호출 — 합성 ≠ Grade (spec §1.1, §2.13). 본 dataclass에 포함되지 않음.

설계 원칙
---------
- Pure orchestrator. 알고리즘 본체는 각 sub-module에 위임.
- Resolution-independent. compositor.run()은 입력 해상도와 무관 (spec §1.4).
- Default identity 보장: CompositePreset() 기본값 + 동일 shape FG/BG → 기존
  preview_phase3._composite_phase3와 byte-identical (회귀 안전, spec §3.3, §9.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import (
    color_analysis,
    colorspace,
    defocus,
    degrain,
    edge_processing,
    layout,
)
from .anchor_match import (
    AnchorMatchPreset,
    BgAnchors,
    FgAnchors,
    apply_anchor_match,
)
from .cast_match import CastMatchPreset, apply_cast_match
from .color_analysis import BgColorAnalysis, FgColorAnalysis
from .defocus import DefocusPreset
from .degrain import DegrainPreset, GrainPlate
from .edge_processing import (
    EdgeBlendPreset,
    EdgeColorRestorePreset,
    LightWrapPreset,
    OuterHaloPreset,
)
from .layout import LayoutPreset


# ---------------------------------------------------------------------------
# Dataclass: preset / input / output / debug
# ---------------------------------------------------------------------------


@dataclass
class CompositePreset:
    """전체 합성 파이프라인 preset (Stage 1+2+3 + degrain + defocus)."""

    degrain: DegrainPreset = field(default_factory=DegrainPreset)

    # Stage 1: anchor_match는 fg/bg anchors가 동적으로 결정되므로 여기에 둠
    tone: AnchorMatchPreset = field(default_factory=AnchorMatchPreset)
    cast: CastMatchPreset = field(default_factory=CastMatchPreset)

    # Stage 2
    layout: LayoutPreset = field(default_factory=LayoutPreset)

    # Stage 3
    defocus: DefocusPreset = field(default_factory=DefocusPreset)
    edge_restore: EdgeColorRestorePreset = field(
        default_factory=EdgeColorRestorePreset
    )
    light_wrap: LightWrapPreset = field(default_factory=LightWrapPreset)
    outer_halo: OuterHaloPreset = field(default_factory=OuterHaloPreset)
    edge_blend: EdgeBlendPreset = field(default_factory=EdgeBlendPreset)


@dataclass
class CompositingInput:
    """compositor.run() 입력. 모든 ndarray는 sRGB float32 [0,1] 가정."""

    fg: np.ndarray
    bg: np.ndarray
    alpha: np.ndarray
    skin_mask: np.ndarray | None = None
    depth_map: np.ndarray | None = None  # v1.6 미사용, v1.7 defocus용

    # Optional FG overlay (인물 앞 element)
    overlay: np.ndarray | None = None
    overlay_alpha: np.ndarray | None = None

    # 측정 캐시 (preview에서 재사용)
    fg_analysis: FgColorAnalysis | None = None
    bg_analysis: BgColorAnalysis | None = None

    # Stage 1 anchor 입력 (None이면 fallback estimator로 자동 산출 — 호출자
    # 책임. compositor는 받은 anchors를 그대로 사용).
    fg_anchors: FgAnchors | None = None
    bg_anchors: BgAnchors | None = None

    # Stage 1 cast_match override — preview에서 derive_bg_cast_for_match로
    # 산출한 (a, b)를 직접 주입할 때 사용. None이면 preset.cast.a/b 사용.
    cast_a_override: float | None = None
    cast_b_override: float | None = None


@dataclass
class CompositingOutput:
    """compositor.run() 출력."""

    rgb: np.ndarray  # sRGB float32 [0,1]
    alpha: np.ndarray  # float32 [0,1]

    # Phase 6 grain.py가 사용. v1.6 placeholder는 zeros residual.
    grain_plates: dict[str, GrainPlate] = field(default_factory=dict)

    # Debug snapshot (DebugConfig.enabled=True일 때만 채워짐)
    intermediates: dict | None = None


@dataclass
class DebugConfig:
    """Debug intermediate 수집 설정 (spec §4.4.1)."""

    enabled: bool = False
    intermediate_resolution: tuple[int, int] = (1280, 720)
    full_res_stages: list[str] = field(
        default_factory=lambda: ["00_input_fg", "00_input_bg", "05_output"]
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class CompositingPipeline:
    """v1.6 합성 파이프라인 오케스트레이터.

    사용:
        pipeline = CompositingPipeline(preset)
        output = pipeline.run(input)

    Post-processing은 외부 chain으로 호출 (spec §B.5).
    """

    def __init__(
        self,
        preset: CompositePreset,
        debug: DebugConfig | None = None,
    ) -> None:
        self.preset = preset
        self.debug = debug or DebugConfig()

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def run(self, input: CompositingInput) -> CompositingOutput:
        intermediates: dict | None = {} if self.debug.enabled else None

        # ── Pre-Stage: Degrain (placeholder, identity by default) ───────
        clean_bg, bg_plate = degrain.extract_bg(input.bg, self.preset.degrain)
        clean_fg, fg_plate = degrain.extract_fg(
            input.fg, input.alpha, self.preset.degrain
        )

        if intermediates is not None:
            self._snapshot(intermediates, "00_input_fg", input.fg)
            self._snapshot(intermediates, "00_input_bg", input.bg)
            self._snapshot(intermediates, "01_clean_fg", clean_fg)
            self._snapshot(intermediates, "01_clean_bg", clean_bg)

        # ── 측정 (캐시 가능) ────────────────────────────────────────────
        fg_an = input.fg_analysis or color_analysis.analyze_fg(
            clean_fg, input.alpha
        )
        bg_an = input.bg_analysis or color_analysis.analyze_bg(clean_bg)

        # ── Stage 1: Color Match (Oklab) ────────────────────────────────
        fg_oklab = colorspace.srgb_to_oklab(clean_fg)

        fg_anchors = input.fg_anchors
        bg_anchors = input.bg_anchors
        if fg_anchors is not None and bg_anchors is not None:
            fg_oklab = apply_anchor_match(
                fg_oklab, fg_anchors, bg_anchors, self.preset.tone
            )
        # anchors가 None이면 anchor_match 스킵 (호출자가 fg_an/bg_an만 주는
        # 시나리오 — anchor 결정은 preset/resolver 책임).

        cast_preset = self.preset.cast
        if (
            input.cast_a_override is not None
            or input.cast_b_override is not None
        ):
            a_used = (
                input.cast_a_override
                if input.cast_a_override is not None
                else cast_preset.a
            )
            b_used = (
                input.cast_b_override
                if input.cast_b_override is not None
                else cast_preset.b
            )
            cast_preset = CastMatchPreset(
                a=a_used,
                b=b_used,
                strength_shadow=cast_preset.strength_shadow,
                strength_midtone=cast_preset.strength_midtone,
                strength_highlight=cast_preset.strength_highlight,
            )
        fg_oklab = apply_cast_match(fg_oklab, cast_preset, alpha=input.alpha)

        if intermediates is not None:
            self._snapshot(
                intermediates, "02_stage1_fg", colorspace.oklab_to_srgb(fg_oklab)
            )

        # ── Stage 1 → Stage 2 색공간 전이 ───────────────────────────────
        fg_linear = colorspace.oklab_to_linear(fg_oklab)
        bg_linear = colorspace.srgb_to_linear(clean_bg)

        # ── Stage 2: Spatial Layout (Linear straight) ───────────────────
        fg_linear, alpha_xf, skin_xf, bg_linear = layout.apply(
            fg_linear,
            input.alpha,
            input.skin_mask,
            bg_linear,
            self.preset.layout,
        )
        # skin_xf는 v1.6 합성 chain에서는 사용하지 않음 (post-processing용).
        del skin_xf

        if intermediates is not None:
            self._snapshot(
                intermediates,
                "03_stage2_fg",
                colorspace.linear_to_srgb(fg_linear),
            )
            self._snapshot(
                intermediates,
                "03_stage2_bg",
                colorspace.linear_to_srgb(bg_linear),
            )

        # ── Stage 3a: Defocus (placeholder, identity) ───────────────────
        bg_linear = defocus.apply_bg(
            bg_linear, self.preset.defocus, input.depth_map
        )
        fg_linear = defocus.apply_fg(
            fg_linear, alpha_xf, self.preset.defocus, input.depth_map
        )

        # ── Stage 3b: Edge processing chain (Phase 3+4) ─────────────────
        composite, alpha_out = edge_processing.apply(
            fg_linear,
            bg_linear,
            alpha_xf,
            edge_restore=self.preset.edge_restore,
            light_wrap_preset=self.preset.light_wrap,
            outer_halo_preset=self.preset.outer_halo,
            edge_blend_preset=self.preset.edge_blend,
        )

        # ── Stage 3c: Optional overlay (인물 앞 element) ────────────────
        if (
            self.preset.layout.overlay_enabled
            and input.overlay is not None
            and input.overlay_alpha is not None
        ):
            composite, alpha_out = layout.apply_overlay(
                composite,
                alpha_out,
                input.overlay,
                input.overlay_alpha,
                self.preset.layout,
            )

        if intermediates is not None:
            self._snapshot(intermediates, "04_composite_linear", composite)

        # ── 출력: Linear → sRGB ─────────────────────────────────────────
        rgb = colorspace.linear_to_srgb(composite)

        if intermediates is not None:
            self._snapshot(intermediates, "05_output", rgb)

        return CompositingOutput(
            rgb=rgb,
            alpha=alpha_out,
            grain_plates={"bg": bg_plate, "fg": fg_plate},
            intermediates=intermediates,
        )

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _snapshot(
        self, store: dict, key: str, arr: np.ndarray
    ) -> None:
        """Debug intermediate 저장. full_res_stages는 그대로, 나머지는 다운샘플."""
        if key in self.debug.full_res_stages:
            store[key] = arr.copy()
            return
        target_w, target_h = self.debug.intermediate_resolution
        if arr.ndim < 2 or arr.shape[1] <= target_w:
            store[key] = arr.copy()
            return
        store[key] = cv2.resize(
            arr, (target_w, target_h), interpolation=cv2.INTER_AREA
        )
