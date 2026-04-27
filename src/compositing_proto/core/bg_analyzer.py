"""
bg_analyzer.py — 배경 이미지 분석 → 프리셋 파라미터 자동 계산

사용 시점: 배경 생산 파이프라인 (오프라인). 촬영 런타임 사용 금지.

분석 대상: display BG (아웃포커스 처리된 최종 합성용 배경)
         원칙: 인물이 맞춰야 하는 상대는 원본이 아니라 표시 배경

출력:
    saturation_bg  → SaturationPreset.bg_* 필드에 저장
    tone_curve_bg  → ToneCurvePreset.bg_* 필드에 저장
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

from .colorspace import srgb_to_oklab, oklab_chroma, luminance_zone_weights


# ── 분석 결과 구조체 ──────────────────────────────────────────────────────────

@dataclass
class BgAnalysisResult:
    """오프라인 분석 결과. 프리셋 JSON의 bg_* 필드로 직렬화한다."""

    # 채도 분석 (saturation용)
    chroma_shadow:    float = 0.0   # BG subject patch의 shadow zone chroma
    chroma_midtone:   float = 0.0
    chroma_highlight: float = 0.0

    # 루미넌스 분석 (tone curve용)
    L_mean: float = 0.5   # BG patch 평균 밝기 (Oklab L)
    L_p10:  float = 0.2   # 10th percentile (shadow 기준)
    L_p90:  float = 0.85  # 90th percentile (highlight 기준)

    # 분석 메타
    subject_bbox_frac: tuple = (0.25, 0.10, 0.75, 0.90)

    def saturation_scales(
        self,
        fg_chroma_shadow:    float,
        fg_chroma_midtone:   float,
        fg_chroma_highlight: float,
        clamp_range:         tuple = (0.75, 1.25),
    ) -> dict[str, float]:
        """BG/FG chroma 비율 → saturation scale 보정값.

        FG 채도를 BG 채도 맥락에 맞추는 비율.
        1.0 = 변화없음, <1 = 채도 줄임, >1 = 채도 늘림.
        Clamp으로 과도한 보정 방지.

        fg_chroma_*: 촬영 시점에서 측정한 FG의 zone별 chroma
                     (skin/edge 제외 robust percentile)
        """
        lo, hi = clamp_range
        def ratio(bg, fg):
            if fg < 0.02:   # FG zone이 거의 무채색 → 비율 의미없음, neutral 유지
                return 1.0
            return float(np.clip(bg / max(fg, 0.01), lo, hi))

        return {
            "bg_shadow_scale":    ratio(self.chroma_shadow,    fg_chroma_shadow),
            "bg_midtone_scale":   ratio(self.chroma_midtone,   fg_chroma_midtone),
            "bg_highlight_scale": ratio(self.chroma_highlight, fg_chroma_highlight),
        }

    def tone_curve_bias(self, ev_scale: float = 0.12) -> dict[str, float]:
        """BG 루미넌스 분포 → tone curve 미세 조정값.

        ev_offset     : BG 평균 밝기 기반 exposure 보정 (안전하게 작게)
        shadow_lift   : BG 하단이 들려있으면 (foggy/hazy) → FG shadow lift
        highlight_rolloff: BG 상단이 압축되어있으면 → FG highlight rolloff
        """
        # EV offset: BG가 밝으면 약간 lift, 어두우면 약간 pull
        ev_offset = float(np.clip((self.L_mean - 0.50) * ev_scale, -0.06, 0.06))

        # Shadow lift: BG 10th%ile이 높으면 (안개/흐린 날) shadow를 들어올림
        # BG p10 > 0.20이면 shadow 명부 처리 필요
        shadow_lift = float(np.clip((self.L_p10 - 0.20) * 0.40, 0.0, 0.08))

        # Highlight rolloff: BG p90 < 0.82이면 highlight를 약간 당김
        highlight_rolloff = float(np.clip((0.82 - self.L_p90) * 0.40, 0.0, 0.08))

        return {
            "bg_ev_offset":          ev_offset,
            "bg_shadow_lift":        shadow_lift,
            "bg_highlight_rolloff":  highlight_rolloff,
        }


# ── 분석 함수 ─────────────────────────────────────────────────────────────────

def analyze_background(
    bg_srgb: np.ndarray,
    subject_bbox_frac: tuple[float, float, float, float] = (0.25, 0.10, 0.75, 0.90),
    display_version: Optional[np.ndarray] = None,
    display_blend: float = 0.80,
) -> BgAnalysisResult:
    """배경 이미지를 분석해 BgAnalysisResult 반환.

    Args:
        bg_srgb           : 원본 배경 (or 아웃포커스 display 버전)
        subject_bbox_frac : (x0, y0, x1, y1) — 인물이 설 위치 fraction
        display_version   : 아웃포커스 처리된 최종 표시 버전 (있으면 우선 사용)
        display_blend     : display/original 혼합 비율 (1.0=display만)

    포토부스는 인물 위치가 고정이므로 subject_bbox_frac도 고정.
    배경 생산 시 1회만 실행.
    """
    H, W = bg_srgb.shape[:2]
    x0_f, y0_f, x1_f, y1_f = subject_bbox_frac
    x0 = int(x0_f * W); x1 = int(x1_f * W)
    y0 = int(y0_f * H); y1 = int(y1_f * H)

    # 분석 대상: display_version이 있으면 혼합, 없으면 원본
    if display_version is not None:
        src = _norm(bg_srgb) * (1 - display_blend) + _norm(display_version) * display_blend
    else:
        src = _norm(bg_srgb)

    patch = srgb_to_oklab(src[y0:y1, x0:x1])   # HxWx3 Oklab
    patch_L = patch[..., 0]
    patch_C = oklab_chroma(patch)                # HxW chroma

    # ── Zone별 chroma (robust percentile, 외곽값 제거) ─────────────────────
    shadow_w, midtone_w, highlight_w = luminance_zone_weights(patch_L)

    def zone_chroma(zone_w: np.ndarray, threshold: float = 0.5) -> float:
        px = patch_C[zone_w > threshold]
        if len(px) < 20:
            return 0.0
        # 20th~80th percentile mean — outlier robust
        p20, p80 = np.percentile(px, [20, 80])
        return float(np.clip(px[(px >= p20) & (px <= p80)].mean(), 0.0, 0.5))

    chroma_shadow    = zone_chroma(shadow_w)
    chroma_midtone   = zone_chroma(midtone_w)
    chroma_highlight = zone_chroma(highlight_w)

    # ── 루미넌스 분포 ─────────────────────────────────────────────────────
    L_flat  = patch_L.ravel()
    L_mean  = float(np.mean(L_flat))
    L_p10   = float(np.percentile(L_flat, 10))
    L_p90   = float(np.percentile(L_flat, 90))

    return BgAnalysisResult(
        chroma_shadow=chroma_shadow,
        chroma_midtone=chroma_midtone,
        chroma_highlight=chroma_highlight,
        L_mean=L_mean,
        L_p10=L_p10,
        L_p90=L_p90,
        subject_bbox_frac=subject_bbox_frac,
    )


def compute_fg_chroma_reference(
    fg_srgb: np.ndarray,
    alpha: np.ndarray,
    skin_mask: np.ndarray,
) -> dict[str, float]:
    """FG zone별 chroma 기준값 계산 (skin + edge 제외 후 robust percentile).

    촬영 시점에서 1회 계산해 BgAnalysisResult.saturation_scales()에 넘긴다.
    흰/회색 배경 촬영이면 배경이 FG zone 통계를 오염시키므로 alpha mask 필수.
    """
    fg_oklab = srgb_to_oklab(_norm(fg_srgb))
    fg_C     = oklab_chroma(fg_oklab)   # HxW
    fg_L     = fg_oklab[..., 0]

    # edge band (alpha 전환부): FG 엣지는 배경 혼합으로 chroma 오염
    alpha_u8 = (alpha * 255).astype(np.uint8)
    import cv2
    eroded   = cv2.erode(alpha_u8,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9)),
                         iterations=2)
    edge_band = (alpha_u8.astype(np.float32) - eroded) / 255.0

    # 유효 픽셀: alpha 내부 + skin 제외 + edge 제외
    valid = (alpha > 0.8) & (skin_mask < 0.3) & (edge_band < 0.3)

    shadow_w, midtone_w, highlight_w = luminance_zone_weights(fg_L)

    def zone_ref(zone_w):
        mask = valid & (zone_w > 0.5)
        px   = fg_C[mask]
        if len(px) < 10:
            return 0.12   # fallback: neutral chroma
        p20, p80 = np.percentile(px, [20, 80])
        safe = px[(px >= p20) & (px <= p80)]
        return float(safe.mean()) if len(safe) > 0 else 0.12

    return {
        "fg_chroma_shadow":    zone_ref(shadow_w),
        "fg_chroma_midtone":   zone_ref(midtone_w),
        "fg_chroma_highlight": zone_ref(highlight_w),
    }


def _norm(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)
