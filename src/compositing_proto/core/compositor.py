"""
compositor.py — 합성 파이프라인 오케스트레이터

실행 순서:
    1. 뷰티 리터치 — 외부 처리 가정 (스코프 외)
    2. Layer 1: Tone Curve       (Oklab L)
    3. Layer 2: Saturation       (Oklab C)
    4. Layer 3: Ambient Adapt    (Oklab a,b — 방향성 모델)
    5. Layer 3.5: Skin Adapt     (Oklab L,C — 환경 적응)
    6. Layer 4: Light Wrap       (linear RGB: edge extend → composite → wrap → edge blur)
    7. Finishing: Zone LUT + Grain
    8. QC (최종 결과 기준)

v1.5 수정:
    - bg_linear 미정의 버그 수정
    - Zone LUT: composite 결과의 FG 영역에 직접 적용하도록 변경
    - QC: 최종 result를 Oklab 역변환하여 측정 (L4+finishing 반영)
    - Matte QC 지표 추가 (alpha_edge_noise)
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .colorspace    import srgb_to_linear, linear_to_srgb, srgb_to_oklab, oklab_to_srgb
from .tone_curve    import ToneCurvePreset, apply_tone_curve
from .saturation    import SaturationPreset, apply_saturation
from .ambient_adapt import AmbientPreset, DirectionalTint, apply_ambient
from .edge_processing import LightWrapPreset, apply_light_wrap
from .skin_adapt    import SkinAdaptPreset, apply_skin_adapt
from .finishing     import FinishingPreset, apply_grain, apply_zone_lut
from .booth_config  import BoothConfig


# ── Preset ────────────────────────────────────────────────────────────────────

@dataclass
class CompositePreset:
    background_id:  str = "unknown"
    tone_curve:     ToneCurvePreset  = field(default_factory=lambda: ToneCurvePreset(type="A"))
    saturation:     SaturationPreset = field(default_factory=SaturationPreset)
    ambient_adaptation: AmbientPreset = field(default_factory=AmbientPreset)
    light_wrap:     LightWrapPreset  = field(default_factory=LightWrapPreset)
    skin_adapt:     SkinAdaptPreset  = field(default_factory=SkinAdaptPreset)
    finishing:      FinishingPreset  = field(default_factory=FinishingPreset)
    subject_depth_norm: float = 0.5
    skin_damping:   float = 0.4

    @classmethod
    def from_dict(cls, d: dict) -> "CompositePreset":
        tc_d  = d.get("tone_curve", {})
        sat_d = d.get("saturation", {})
        amb_d = d.get("ambient_adaptation", {})
        lw_d  = d.get("light_wrap", {})

        # ambient: v1.2 방향성 스키마 or v1.0/v1.1 레거시 flat 스키마
        if "sky" in amb_d or "ground" in amb_d:
            ambient = AmbientPreset.from_dict(amb_d)
        elif "tint_oklab_a" in amb_d:
            ambient = AmbientPreset.from_legacy(
                a=amb_d.get("tint_oklab_a", 0.0),
                b=amb_d.get("tint_oklab_b", 0.0),
                strength_shadow=amb_d.get("strength_shadow", 0.75),
                strength_midtone=amb_d.get("strength_midtone", 0.25),
                strength_highlight=amb_d.get("strength_highlight", 0.0),
            )
        else:
            ambient = AmbientPreset()

        return cls(
            background_id=d.get("background_id", "unknown"),
            tone_curve=ToneCurvePreset(
                type=tc_d.get("type", "A"),
                anchors=tc_d.get("anchors", [[0,0],[64,64],[128,128],[192,192],[255,255]]),
                contrast_preserve=tc_d.get("contrast_preserve", 0.7),
                bg_ev_offset        =tc_d.get("bg_ev_offset", 0.0),
                bg_shadow_lift      =tc_d.get("bg_shadow_lift", 0.0),
                bg_highlight_rolloff=tc_d.get("bg_highlight_rolloff", 0.0),
                bg_influence        =tc_d.get("bg_influence", 0.0),
            ),
            saturation=SaturationPreset(**{k: v for k, v in sat_d.items() if not k.startswith("_")}),
            ambient_adaptation=ambient,
            light_wrap=LightWrapPreset(**{k: v for k, v in lw_d.items()}),
            skin_adapt=SkinAdaptPreset(**{k: v for k, v in d.get('skin_adapt', {}).items()}),
            finishing=FinishingPreset(**{k: v for k, v in d.get('finishing', {}).items()}),
            skin_damping=d.get("skin_damping", 0.4),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "CompositePreset":
        with open(path) as f:
            return cls.from_dict(json.load(f))


# ── QC ────────────────────────────────────────────────────────────────────────

@dataclass
class QCResult:
    skin_delta_e:       float
    skin_hue_drift_deg: float
    clipping_ratio:     float
    alpha_edge_noise:   float = 0.0    # v1.5: matte 품질 지표
    passed: bool = False

    SKIN_DELTA_E_LIMIT    = 5.0
    SKIN_HUE_DRIFT_LIMIT  = 5.0
    CLIPPING_RATIO_LIMIT  = 0.001
    ALPHA_EDGE_NOISE_LIMIT = 0.15   # gradient HF 비율 임계값

    def __post_init__(self):
        self.passed = (
            self.skin_delta_e       < self.SKIN_DELTA_E_LIMIT and
            self.skin_hue_drift_deg < self.SKIN_HUE_DRIFT_LIMIT and
            self.clipping_ratio     < self.CLIPPING_RATIO_LIMIT
        )

    @property
    def matte_warning(self) -> bool:
        """Matte 품질 경고 여부. passed와 별도로 관리."""
        return self.alpha_edge_noise > self.ALPHA_EDGE_NOISE_LIMIT

    def __str__(self):
        s = "✅ PASS" if self.passed else "❌ FAIL"
        m = " ⚠️ MATTE" if self.matte_warning else ""
        return (f"QC {s}{m}\n"
                f"  Skin ΔE    : {self.skin_delta_e:.3f}  (limit {self.SKIN_DELTA_E_LIMIT})\n"
                f"  Hue drift  : {self.skin_hue_drift_deg:.2f}°  (limit {self.SKIN_HUE_DRIFT_LIMIT}°)\n"
                f"  Clipping   : {self.clipping_ratio*100:.4f}%  (limit {self.CLIPPING_RATIO_LIMIT*100:.3f}%)\n"
                f"  Edge noise : {self.alpha_edge_noise:.4f}  (warn {self.ALPHA_EDGE_NOISE_LIMIT})")


# ── Pipeline ──────────────────────────────────────────────────────────────────

class CompositingPipeline:
    def __init__(
        self,
        preset: CompositePreset,
        booth_config: Optional[BoothConfig] = None,
    ):
        self.preset       = preset
        self.booth_config = booth_config or BoothConfig.default()

    @classmethod
    def from_preset_file(
        cls,
        path: str | Path,
        booth_config: Optional[BoothConfig] = None,
    ) -> "CompositingPipeline":
        return cls(CompositePreset.from_file(path), booth_config=booth_config)

    def run(
        self,
        fg_srgb:    np.ndarray,    # HxWx3 float32 or uint8 sRGB
        bg_srgb:    np.ndarray,    # HxWx3
        alpha:      np.ndarray,    # HxW float [0,1]
        skin_mask:  np.ndarray,    # HxW float [0,1]
        hair_mask:  Optional[np.ndarray] = None,   # HxW — optional
        debug:      bool = False,
    ) -> tuple[np.ndarray, QCResult, dict]:
        """4-Layer 합성 파이프라인 실행.

        Returns:
            result_srgb   : HxWx3 float32 sRGB
            qc            : QCResult
            intermediates : 중간 이미지 dict (debug=True 시만 채워짐)
        """
        p  = self.preset
        d  = p.skin_damping
        bc = self.booth_config

        fg = _norm(fg_srgb)
        bg = _norm(bg_srgb)

        intermediates = {}
        if debug:
            intermediates["00_fg"]        = fg.copy()
            intermediates["01_bg"]        = bg.copy()
            intermediates["02_alpha"]     = alpha.copy()
            intermediates["02_skin_mask"] = skin_mask.copy()

        fg_oklab      = srgb_to_oklab(fg)
        fg_oklab_orig = fg_oklab.copy()

        # ── Layer 1: Tone Curve ───────────────────────────────────────────
        fg_oklab = apply_tone_curve(fg_oklab, skin_mask, p.tone_curve, skin_damping=d)
        if debug:
            intermediates["03_l1_tone"] = oklab_to_srgb(fg_oklab).copy()

        # ── Layer 2: Saturation ───────────────────────────────────────────
        fg_oklab = apply_saturation(fg_oklab, skin_mask, p.saturation, skin_damping=d)
        if debug:
            intermediates["04_l2_sat"] = oklab_to_srgb(fg_oklab).copy()

        # ── Layer 3: Ambient (방향성) ─────────────────────────────────────
        fg_oklab = apply_ambient(
            fg_oklab, skin_mask, p.ambient_adaptation,
            skin_damping=d,
            alpha=alpha,
            booth_config=bc,
            hair_mask=hair_mask,
        )
        if debug:
            intermediates["05_l3_ambient"] = oklab_to_srgb(fg_oklab).copy()

        # ── Layer 3.5: Skin Adaptation ──────────────────────────────────
        fg_oklab = apply_skin_adapt(
            fg_oklab, skin_mask, p.skin_adapt, alpha=alpha
        )
        if debug:
            intermediates["05b_l35_skin"] = oklab_to_srgb(fg_oklab).copy()

        # ── Layer 4: Light Wrap + Composite ───────────────────────────────
        fg_linear = srgb_to_linear(oklab_to_srgb(fg_oklab))
        bg_linear = srgb_to_linear(bg)    # v1.5 fix: bg_linear 누락 수정
        comp_lin  = apply_light_wrap(fg_linear, bg_linear, alpha, p.light_wrap,
                                     skin_mask=skin_mask)
        result    = linear_to_srgb(comp_lin)

        if debug:
            intermediates["06_composite"] = result.copy()
            diff5 = np.abs(oklab_to_srgb(fg_oklab_orig) - result) * 5
            intermediates["07_diff_total"] = np.clip(diff5, 0, 1)

        # ── Finishing ────────────────────────────────────────────────────
        # v1.5 fix: Zone LUT를 composite 결과의 FG 영역에 직접 적용
        if p.finishing.zone_lut_enabled:
            result = _apply_zone_lut_to_composite(
                result, alpha, skin_mask, p.tone_curve.anchors,
                p.finishing, skin_damping=d,
            )

        if p.finishing.grain_enabled:
            result = apply_grain(result, bg, alpha, p.finishing)
            if debug:
                intermediates["06b_grain"] = result.copy()

        # ── QC (v1.5: 최종 result 기준으로 측정) ────────────────────────
        result_oklab = srgb_to_oklab(result)
        qc = _compute_qc(fg_oklab_orig, result_oklab, skin_mask, alpha, comp_lin)
        if debug:
            intermediates["08_qc"] = {
                "skin_delta_e":     qc.skin_delta_e,
                "skin_hue_drift":   qc.skin_hue_drift_deg,
                "clipping_ratio":   qc.clipping_ratio,
                "alpha_edge_noise": qc.alpha_edge_noise,
                "passed":           qc.passed,
                "matte_warning":    qc.matte_warning,
            }

        return result, qc, intermediates


# ── Zone LUT on composite (v1.5) ─────────────────────────────────────────────

def _apply_zone_lut_to_composite(
    result_srgb: np.ndarray,   # HxWx3 sRGB
    alpha:       np.ndarray,   # HxW
    skin_mask:   np.ndarray,
    base_anchors: list,
    finishing:   FinishingPreset,
    skin_damping: float,
) -> np.ndarray:
    """Zone LUT를 composite 결과의 FG 영역에 적용.

    v1.5 변경: 이전에는 fg_oklab에 적용했지만 composite 이후에 실행되어
    결과에 반영되지 않았음 (dead code). 이제 composite 결과를 Oklab으로
    변환 → zone LUT 적용 → sRGB 복원하여 직접 반영.
    """
    result_oklab = srgb_to_oklab(result_srgb)
    result_oklab = apply_zone_lut(
        result_oklab, skin_mask, base_anchors,
        finishing, skin_damping=skin_damping,
    )
    adjusted = oklab_to_srgb(result_oklab)

    # alpha로 마스크: FG 영역만 적용, BG는 원본 유지
    a3 = alpha[..., np.newaxis]
    return (adjusted * a3 + result_srgb * (1.0 - a3)).astype(np.float32)


# ── QC (v1.5) ────────────────────────────────────────────────────────────────

def _compute_qc(
    lab_before:  np.ndarray,   # 원본 FG Oklab
    lab_after:   np.ndarray,   # 최종 result Oklab (v1.5: composite+finishing 포함)
    skin_mask:   np.ndarray,
    alpha:       np.ndarray,
    comp_lin:    np.ndarray,
) -> QCResult:
    sk = skin_mask > 0.5
    if sk.any():
        b = lab_before[sk]; a = lab_after[sk]
        delta_e  = float(np.mean(np.linalg.norm(a - b, axis=-1)))
        hue_b    = np.degrees(np.arctan2(b[:, 2], b[:, 1]))
        hue_a    = np.degrees(np.arctan2(a[:, 2], a[:, 1]))
        hue_diff = np.abs((hue_a - hue_b + 180) % 360 - 180)
        hue_drift= float(np.mean(hue_diff))
    else:
        delta_e = hue_drift = 0.0

    clip_ratio = float(np.mean((comp_lin < 0) | (comp_lin > 1)))

    # v1.5: Matte 품질 지표 — alpha gradient의 고주파 비율
    edge_noise = _measure_alpha_edge_noise(alpha)

    return QCResult(
        skin_delta_e=delta_e,
        skin_hue_drift_deg=hue_drift,
        clipping_ratio=clip_ratio,
        alpha_edge_noise=edge_noise,
    )


def _measure_alpha_edge_noise(alpha: np.ndarray) -> float:
    """Alpha 엣지의 고주파 노이즈 비율 측정.

    알고리즘:
        1. Alpha의 gradient magnitude 계산
        2. 엣지 영역(gradient > threshold) 추출
        3. 엣지 영역 내 고주파 성분 비율 = (gradient - smoothed_gradient) / gradient

    높은 값 = matte 엣지가 거칠다 → wrap/bleed 아티팩트 위험
    """
    import cv2

    # gradient magnitude
    gx = cv2.Sobel(alpha.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(alpha.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx**2 + gy**2)

    # 엣지 영역만
    edge_mask = grad > 0.05
    if edge_mask.sum() < 50:
        return 0.0

    # smoothed gradient (저주파)
    grad_smooth = cv2.GaussianBlur(grad, (0,0), sigmaX=2.0, sigmaY=2.0)

    # 고주파 비율
    hf = np.abs(grad - grad_smooth)
    edge_hf = hf[edge_mask]
    edge_grad = grad[edge_mask]

    return float(np.mean(edge_hf / np.maximum(edge_grad, 1e-6)))


def _norm(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)
