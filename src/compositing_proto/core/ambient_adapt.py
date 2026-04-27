"""
ambient_adapt.py — Layer 3: 방향성 환경광 적응 (Oklab a, b 시프트)

v1.0: 단일 전역 (a,b) 벡터
v1.1: alpha 게이팅 추가 (블랙배경 아티팩트 수정)
v1.2: 방향성 모델 — sky/ground/side 분해 + height LUT + 부위별 weight

설계 원칙:
  L 채널 불변, a/b만 시프트
  방향별 틴트를 height LUT × luminance zone × region weight로 배합
  alpha 게이팅 필수 (배경 픽셀 contribution=0)

물리적 근거:
  - sky tint: 상단 환경광 (daylight scatter, ceiling bounce)
  - ground tint: 하단 환경광 (floor/grass bounce, 따뜻한 반사)
  - side tint: 편측 광원 (창문, practical lamp) — optional
  피사체 높이에 따라 각 방향의 기여도가 달라짐
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING
import numpy as np

from .colorspace import luminance_zone_weights

if TYPE_CHECKING:
    from .booth_config import BoothConfig


# ── 데이터 구조 ───────────────────────────────────────────────────────────────

@dataclass
class DirectionalTint:
    """단일 방향의 Oklab a,b 틴트."""
    a: float = 0.0   # + = 적색/마젠타, - = 녹색
    b: float = 0.0   # + = 황색/amber, - = 청색/cyan

    def is_zero(self) -> bool:
        return self.a == 0.0 and self.b == 0.0


@dataclass
class RegionWeights:
    """피사체 부위별 ambient 수용 보정 계수."""
    # sky tint 수용 배율 (1.0 = 기본)
    skin_sky:    float = 0.70   # 피부: sky 영향 약간 줄임 (실내 조명이 이미 커버)
    nonskin_sky: float = 1.00   # 의상/배경: 기준
    hair_sky:    float = 1.20   # 헤어 엣지: sky 영향 강하게 (실제 top 위치)

    # ground tint 수용 배율
    skin_ground:    float = 0.45  # 피부: ground bounce 많이 줄임 (얼굴은 bounce 적게 받음)
    nonskin_ground: float = 1.00  # 의상 하단, 다리: 기준
    hair_ground:    float = 0.60  # 헤어: 중간


@dataclass
class AmbientPreset:
    """방향성 환경광 프리셋.

    sky   : 상단 환경광 (하늘, 천장)
    ground: 하단 환경광 (바닥, 풀, 지면 반사)
    side_L/R: 편측 광원 — None이면 비활성 (대부분의 배경에서 None)

    luminance zone strength는 방향별 틴트 강도의 루미넌스 배율.
    (물리: 섀도우에서 환경광이 더 잘 드러남)
    """
    sky:    DirectionalTint = field(default_factory=DirectionalTint)
    ground: DirectionalTint = field(default_factory=DirectionalTint)
    side_L: Optional[DirectionalTint] = None  # 왼쪽 편측광
    side_R: Optional[DirectionalTint] = None  # 오른쪽 편측광

    strength_shadow:    float = 0.75
    strength_midtone:   float = 0.25
    strength_highlight: float = 0.0

    region: RegionWeights = field(default_factory=RegionWeights)

    def is_zero(self) -> bool:
        return (self.sky.is_zero() and self.ground.is_zero()
                and (self.side_L is None or self.side_L.is_zero())
                and (self.side_R is None or self.side_R.is_zero()))

    @classmethod
    def from_dict(cls, d: dict) -> "AmbientPreset":
        def _tint(td: Optional[dict]) -> Optional[DirectionalTint]:
            if td is None:
                return None
            return DirectionalTint(a=td.get("a", 0.0), b=td.get("b", 0.0))

        sky_d    = d.get("sky", {})
        ground_d = d.get("ground", {})
        side_L_d = d.get("side_L")
        side_R_d = d.get("side_R")
        region_d = d.get("region", {})

        return cls(
            sky=DirectionalTint(a=sky_d.get("a",0), b=sky_d.get("b",0)),
            ground=DirectionalTint(a=ground_d.get("a",0), b=ground_d.get("b",0)),
            side_L=_tint(side_L_d),
            side_R=_tint(side_R_d),
            strength_shadow=d.get("strength_shadow", 0.75),
            strength_midtone=d.get("strength_midtone", 0.25),
            strength_highlight=d.get("strength_highlight", 0.0),
            region=RegionWeights(**region_d) if region_d else RegionWeights(),
        )

    @classmethod
    def from_legacy(cls, a: float, b: float, **kwargs) -> "AmbientPreset":
        """v1.0/v1.1 단일 벡터 프리셋에서 변환.
        sky = ground = 동일 틴트 (방향 무구분).
        """
        tint = DirectionalTint(a=a, b=b)
        return cls(sky=tint, ground=tint, **kwargs)


# ── 핵심 함수 ─────────────────────────────────────────────────────────────────

def apply_ambient(
    fg_oklab: np.ndarray,          # HxWx3 Oklab
    skin_mask: np.ndarray,         # HxW float [0,1]
    preset: AmbientPreset,
    skin_damping: float = 0.4,
    alpha: Optional[np.ndarray] = None,    # HxW — alpha 게이팅 필수
    booth_config: Optional["BoothConfig"] = None,  # height LUT 소스
    hair_mask: Optional[np.ndarray] = None,        # HxW — 없으면 alpha 엣지로 근사
) -> np.ndarray:
    """방향성 환경광 틴트를 Oklab a,b에 적용.

    L 채널은 절대 변경하지 않음.

    적용 공식:
        tint(y,x) = w_sky(y)    * tint_sky
                  + w_ground(y) * tint_ground
                  + w_side_L(x) * tint_side_L   (optional)
                  + w_side_R(x) * tint_side_R   (optional)

        effective = tint * lum_strength * region_weight * alpha_gate * (1 - skin_damp)
    """
    if preset.is_zero():
        return fg_oklab.copy()

    H, W = fg_oklab.shape[:2]
    result = fg_oklab.copy()
    L = result[..., 0]

    # ── 1. Luminance zone strength ─────────────────────────────────────────
    shadow_w, midtone_w, highlight_w = luminance_zone_weights(L)
    lum_strength = (
        shadow_w    * preset.strength_shadow +
        midtone_w   * preset.strength_midtone +
        highlight_w * preset.strength_highlight
    )  # HxW

    # ── 2. Height-based directional weights ────────────────────────────────
    if booth_config is not None:
        height_lut = booth_config.build_height_lut(H)          # (H,)
        w_sky_1d, w_ground_1d = booth_config.height_to_weights(height_lut)
    else:
        # Fallback: smoothstep linear approximation
        h_norm = np.linspace(1.0, 0.0, H, dtype=np.float32)   # top=1, bot=0
        w_sky_1d    = _smoothstep(0.35, 0.85, h_norm)
        w_ground_1d = _smoothstep(0.40, 0.0,  h_norm) ** 1.5

    w_sky_2d    = np.broadcast_to(w_sky_1d[:, None],    (H, W)).astype(np.float32)
    w_ground_2d = np.broadcast_to(w_ground_1d[:, None], (H, W)).astype(np.float32)

    # ── 3. Region weights (부위별 ambient 수용 배율) ───────────────────────
    rw = preset.region

    # hair mask: 없으면 alpha 엣지 구간으로 근사
    if hair_mask is None and alpha is not None:
        hair_mask = _estimate_hair_from_alpha(alpha)

    if hair_mask is None:
        hair_mask = np.zeros((H, W), np.float32)

    # 각 방향별 region weight 맵
    # sky: skin=0.70, hair=1.20, nonskin=1.00
    region_sky    = (np.ones((H,W), np.float32)
                     + skin_mask * (rw.skin_sky    - 1.0)
                     + hair_mask * (rw.hair_sky    - 1.0))

    # ground: skin=0.45, hair=0.60, nonskin=1.00
    region_ground = (np.ones((H,W), np.float32)
                     + skin_mask * (rw.skin_ground - 1.0)
                     + hair_mask * (rw.hair_ground - 1.0))

    region_sky    = np.clip(region_sky,    0.0, 2.0)
    region_ground = np.clip(region_ground, 0.0, 2.0)

    # ── 4. Skin damping ──────────────────────────────────────────────────
    skin_gate = 1.0 - skin_mask * skin_damping   # HxW

    # ── 5. Alpha gating (블랙배경 아티팩트 방지) ─────────────────────────
    alpha_gate = alpha if alpha is not None else np.ones((H,W), np.float32)

    # ── 6. 방향별 효과 합산 ─────────────────────────────────────────────
    delta_a = np.zeros((H, W), np.float32)
    delta_b = np.zeros((H, W), np.float32)

    # sky contribution
    if not preset.sky.is_zero():
        eff_sky = lum_strength * w_sky_2d * region_sky * skin_gate * alpha_gate
        delta_a += preset.sky.a * eff_sky
        delta_b += preset.sky.b * eff_sky

    # ground contribution
    if not preset.ground.is_zero():
        eff_ground = lum_strength * w_ground_2d * region_ground * skin_gate * alpha_gate
        delta_a += preset.ground.a * eff_ground
        delta_b += preset.ground.b * eff_ground

    # side_L contribution (optional)
    if preset.side_L is not None and not preset.side_L.is_zero():
        w_side_L = _lateral_weight(W, side="left")   # (W,)
        w_side_L_2d = np.broadcast_to(w_side_L[None, :], (H, W)).astype(np.float32)
        eff_side_L = lum_strength * w_side_L_2d * skin_gate * alpha_gate
        delta_a += preset.side_L.a * eff_side_L
        delta_b += preset.side_L.b * eff_side_L

    # side_R contribution (optional)
    if preset.side_R is not None and not preset.side_R.is_zero():
        w_side_R = _lateral_weight(W, side="right")
        w_side_R_2d = np.broadcast_to(w_side_R[None, :], (H, W)).astype(np.float32)
        eff_side_R = lum_strength * w_side_R_2d * skin_gate * alpha_gate
        delta_a += preset.side_R.a * eff_side_R
        delta_b += preset.side_R.b * eff_side_R

    result[..., 1] += delta_a
    result[..., 2] += delta_b

    # L 불변 보장
    result[..., 0] = fg_oklab[..., 0]

    return result


# ── 내부 유틸 ─────────────────────────────────────────────────────────────────

def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-9), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _lateral_weight(W: int, side: str) -> np.ndarray:
    """좌/우 편측광 가중치: 해당 쪽에서 강하고 반대쪽으로 smoothstep 감소."""
    x_norm = np.linspace(0.0, 1.0, W, dtype=np.float32)
    if side == "left":
        return _smoothstep(0.6, 0.0, x_norm)
    else:  # right
        return _smoothstep(0.4, 1.0, x_norm)


def _estimate_hair_from_alpha(alpha: np.ndarray) -> np.ndarray:
    """alpha 엣지 구간을 hair/edge band proxy로 사용.
    alpha ∈ (0.1, 0.8) 인 반투명 전환 구간.
    """
    import cv2
    # alpha 내부(>0.9)를 erode → 남은 경계 구간
    alpha_u8 = (alpha * 255).astype(np.uint8)
    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    eroded   = cv2.erode(alpha_u8, kernel, iterations=2)
    edge_band = np.clip(alpha_u8.astype(np.float32) - eroded.astype(np.float32), 0, 255) / 255.
    return edge_band.astype(np.float32)
