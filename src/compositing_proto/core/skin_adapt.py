"""
skin_adapt.py — Layer 3.5: 피부 적응 (보호 → 환경 적응)

v1.0 이전 구조: skin_damping으로 모든 레이어에서 피부 변화를 줄임 (보호)
v1.0 (이 모듈): 피부를 "보호"가 아니라 "다르게 적응"시킴

물리적 근거:
  - 피부는 SSS(subsurface scattering)로 환경광을 독특하게 받음
  - 의상/배경보다 덜 물들지만, 완전히 격리되면 "따로 노는" 느낌
  - 건강한 피부 채도는 Oklab C ≈ 0.06~0.18 로 좁은 범위
  - L은 BG midtone 방향으로 아주 부드럽게 당기면 "같은 공간" 느낌 향상

처리:
  1. L: BG midtone (L_target) 방향으로 gentle push
  2. C: 건강한 피부 채도 범위로 soft clamp
  3. hue: 완전 보존 (a,b를 C 스케일링으로만 처리)

주의: 모든 파라미터를 보수적으로 유지. 피부는 ΔE 3 이상 변화가 육안으로 보임.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .colorspace import oklab_chroma


@dataclass
class SkinAdaptPreset:
    # ── L adaptation ─────────────────────────────────────────────────────────
    # BG L_mean (bg_analyzer에서 계산)
    L_target: float = 0.50
    # 당기는 강도: 0=없음, 0.12=약한 당김 (보수적 기본값)
    # 지나치면 피부가 뜨거나 가라앉음 — 절대 0.25 넘기지 말것
    L_influence: float = 0.12

    # ── C clamp ───────────────────────────────────────────────────────────────
    # 건강한 피부 Oklab C 범위
    C_min: float = 0.06   # 너무 창백해지는 것 방지
    C_max: float = 0.18   # 과포화 방지 (조명 반사 등으로 일시 이탈 가능)
    # 클램프 강도: 1.0=하드 클램프, 0.5=소프트 (기본)
    C_clamp_strength: float = 0.50

    # ── 공통 ─────────────────────────────────────────────────────────────────
    # 0=skin adaptation 비활성, 1=완전 적용
    # 보수적 기본: 0.7 (30% 완충)
    influence: float = 0.70


def apply_skin_adapt(
    fg_oklab: np.ndarray,       # HxWx3 Oklab
    skin_mask: np.ndarray,      # HxW float [0,1]
    preset: SkinAdaptPreset,
    alpha: Optional[np.ndarray] = None,
) -> np.ndarray:
    """피부 영역에 환경 적응 transform 적용.

    L1-L3의 damping이 "피부를 덜 건드리는" 소극적 보호였다면,
    이 레이어는 피부를 BG 환경에 맞는 target으로 "부드럽게 안내"한다.

    hue는 절대 건드리지 않음. a,b를 동일 배율로 조정해 hue 보존.
    alpha 게이팅: 배경 픽셀에는 적용 안 함.
    """
    if preset.influence == 0.0:
        return fg_oklab.copy()

    result  = fg_oklab.copy()
    alpha_g = alpha if alpha is not None else np.ones(skin_mask.shape, np.float32)

    # 실질 적용 마스크: skin 영역 × alpha × influence
    apply_mask = skin_mask * alpha_g * preset.influence   # HxW [0,1]

    # ── 1. L: BG midtone 방향으로 gentle push ────────────────────────────────
    L = result[..., 0]
    delta_L = (preset.L_target - L) * preset.L_influence
    result[..., 0] = L + delta_L * apply_mask

    # ── 2. C: 건강한 피부 채도 범위로 soft clamp ─────────────────────────────
    # hue 보존: a,b를 같은 배율로 스케일
    a, b = result[..., 1], result[..., 2]
    C = np.sqrt(a**2 + b**2)

    # 소프트 클램프: C가 범위 밖에 있을 때만, clamp_strength 비율로 당김
    C_clamped = np.clip(C, preset.C_min, preset.C_max)
    C_delta   = C_clamped - C                       # 클램프가 원하는 변화량
    C_target  = C + C_delta * preset.C_clamp_strength  # softened
    C_target  = np.maximum(C_target, 1e-6)

    # C 스케일 → a, b에 동일 적용 (hue 보존)
    C_safe = np.maximum(C, 1e-6)
    scale = np.where(C > 1e-6, C_target / C_safe, 1.0)
    # apply_mask: skin 바깥은 scale=1.0 (불변)
    scale_masked = 1.0 + (scale - 1.0) * apply_mask

    result[..., 1] = a * scale_masked
    result[..., 2] = b * scale_masked

    # L 보정 보장 (apply_mask가 float32 정밀도 문제로 미세 오염 방지)
    result[..., 0] = np.clip(result[..., 0], 0.0, 1.0)

    return result
