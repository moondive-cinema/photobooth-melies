"""edge_processing.py — Stage 2 합성 (Phase 3+4 v1.6).

VFX 표준 Despill / Light Wrap / Edge Blend 워크플로우 (Wright, Nuke).
Stage 2는 Linear RGB 도메인에서 동작:
    fg_lin (straight) → restore_edge_color (despill, straight)
                      → × alpha (premul 전환)
                      → compose_over (alpha over, premul)
                      → light_wrap (BG bleed, premul)
                      → edge_blend (matte feathering, premul + alpha)

설계 원칙
---------
- Pure functions. 호출자가 캐싱 자유.
- 비파괴: 입력 배열 변경 안 함, 새 배열 반환.
- restore_edge_color는 alpha=1 / alpha=0 영역을 보존, 엣지 영역만 변경.
- premul 전환은 restore_edge_color 직후 한 번 (호출자 책임). 이 모듈
  내부에서는 compose_over 이후 모든 함수가 premul을 가정.

설계 결정
---------
- restore_edge_color default (`unmix_blend=0.0`)는 v1.5 `_edge_extend`와
  bit-exact 동등 (회귀 안전). `unmix_blend > 0`일 때만 unmixing + thin-region
  branching 경로가 추가로 작용.
- light_wrap, edge_blend 알고리즘은 v1.5 동작 보존. 함수 분리 + 명칭 정리.
- color bleed는 폐기 (light_wrap의 inner-side BG 번짐과 의미 중복).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

# Solid mask 판정 임계 (v1.5 _edge_extend와 동일)
SOLID_ALPHA_THRESHOLD: float = 0.9

# Solid mask 최소 픽셀 수 (이하이면 extrapolation 비활성, fg_lin 그대로 반환)
MIN_SOLID_PIXELS: int = 100

# 0 division 방어 (mask_pushed, alpha_floor denominator 등)
EPS: float = 1e-6

# alpha ≈ 0 영역 보호 임계 (v1.5 _edge_extend와 동일)
EPS_ALPHA: float = 1e-4


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EdgeColorRestorePreset:
    """restore_edge_color 프리셋.

    Attributes:
        extend_radius_px: extrapolation의 안쪽 색 push 반경 (px).
            v1.5 _edge_extend의 erode_px와 동일 의미. blur sigma는 이 값의
            2배 (단 최소 3).
        unmix_blend: unmixing 경로의 가중치. 0=extrapolation only (v1.5
            등동), 1=unmixing 100% (alpha_floor 이상 영역에서). default 0.0
            (검증 후 재결정).
        booth_bg_color: 부스 그레이 Linear RGB 측정값. 컬러체커 캘리브레이션
            으로 결정. None이면 unmixing 경로 비활성 (unmix_blend > 0이라도
            ValueError). 예: (0.18, 0.18, 0.18) for 18% 그레이.
        alpha_floor: unmixing 분모 폭발 방어 floor. alpha < alpha_floor인
            영역은 unmixing 신뢰도 0 (extrap 또는 passthrough). default 0.1
            (검증 후 재결정).
        thin_region_threshold_px: distance transform 기반 thin region 판정
            임계. 안쪽 두께 < 이 값이면 thin region (extrap source 부재로
            간주). default 2.0 (검증 후 재결정).
    """

    extend_radius_px: int = 5
    unmix_blend: float = 0.0
    booth_bg_color: tuple[float, float, float] | None = None
    alpha_floor: float = 0.1
    thin_region_threshold_px: float = 2.0


@dataclass(frozen=True)
class LightWrapPreset:
    """light_wrap 프리셋.

    매트 안쪽 엣지에 BG 색이 번지는 효과 (Wright 표준 light wrap).

    Attributes:
        width_px: wrap band 폭 (px). Erode kernel 반경.
        intensity: wrap 강도. 0=비활성, 1=full (실제는 0.15~0.4 자연 범위).
        screen_ratio: screen blend 비율. 0=additive, 1=screen.
        chroma_damp: 고채도 FG 영역에서 wrap 억제. 0=감쇠 없음, 1=완전 억제.
        light_direction: 주 광원 방향 단위 벡터 (dx, dy). None이면 전방향
            균일. 예: backlit = (0.0, -0.3), side_left = (-0.5, 0.0).
        falloff_softness: wrap_band 부드러움 정도. 0=hard erode (회귀 안전,
            v1.6 fix F2-F4와 bit-exact), 0.25=자연스러운 fall off (default,
            어두운 영역 sharp 경계 완화), 0.5+=매우 부드러움. sigma는
            width_px * falloff_softness로 자동 스케일.
    """

    width_px: int = 8
    intensity: float = 0.3
    screen_ratio: float = 0.65
    chroma_damp: float = 0.40
    light_direction: tuple[float, float] | None = None
    falloff_softness: float = 0.25


@dataclass(frozen=True)
class OuterHaloPreset:
    """outer_halo 프리셋.

    매트 바깥 엣지에 BG 광선이 산란되는 halo 효과 (Glow / Halation의 단순 모델).

    Attributes:
        width_px: halo band 폭 (px). Dilate kernel 반경.
        intensity: halo 강도. **default 0.0 (OFF)**. 사용자가 명시적으로
            켜야 적용. 컬러풀 BG에서 시각적으로 의미 있고, 부스 균일 그레이
            BG에서는 효과 거의 안 보임.
        screen_ratio: screen blend 비율. 0=additive, 1=screen.
        chroma_damp: 고채도 BG 영역에서 halo 억제. 0=감쇠 없음, 1=완전 억제.
        light_direction: 주 광원 방향 단위 벡터 (dx, dy). None이면 전방향 균일.
    """

    width_px: int = 8
    intensity: float = 0.0  # default OFF (light_wrap과의 차이)
    screen_ratio: float = 0.65
    chroma_damp: float = 0.40
    light_direction: tuple[float, float] | None = None


@dataclass(frozen=True)
class EdgeBlendPreset:
    """edge_blend 프리셋.

    Attributes:
        blend_px: Gaussian sigma (px). 0=비활성 (identity skip).
            v1.5 LightWrapPreset.edge_blur_px에서 이동 + rename.
    """

    blend_px: float = 0.8


# ---------------------------------------------------------------------------
# restore_edge_color (Phase 3)
# ---------------------------------------------------------------------------


def restore_edge_color(
    fg_lin: np.ndarray,
    alpha: np.ndarray,
    preset: EdgeColorRestorePreset,
) -> np.ndarray:
    """매트 엣지 영역의 RGB에서 촬영 BG 잔여 제거, 실제 FG 색 복원.

    Hybrid 알고리즘:
    - Extrapolation (default): 안쪽 불투명 색을 엣지로 인색 (v1.5 _edge_extend
      bit-exact 등동).
    - Unmixing (unmix_blend > 0): matting 방정식 역산 (C = αF + (1-α)B → F).
    - Thin-region branching (unmix_blend > 0): distance transform으로 머리카락
      등 thin region 감지, 해당 영역에서는 extrap 신뢰도 0 → unmix만 사용.

    Args:
        fg_lin: (H, W, 3) Linear RGB straight, [0, 1].
        alpha: (H, W) float [0, 1].
        preset: EdgeColorRestorePreset.

    Returns:
        (H, W, 3) Linear RGB straight, [0, 1]. 입력과 동일 dtype/shape.
        alpha=1 영역과 alpha < EPS_ALPHA 영역은 fg_lin과 bit-exact 동등.

    Raises:
        ValueError: extend_radius_px <= 0 또는
            (unmix_blend > 0 and booth_bg_color is None).

    설계 원칙
    ---------
    - Pure function. 입력 배열 비파괴.
    - default unmix_blend=0.0 → v1.5 _edge_extend와 bit-exact 동등 (회귀 안전).
    - unmix_blend > 0일 때만 unmixing + thin-region branching 추가 작용.
    """
    if preset.extend_radius_px <= 0:
        raise ValueError(
            f"extend_radius_px must be > 0, got {preset.extend_radius_px}"
        )
    if preset.unmix_blend > 0.0 and preset.booth_bg_color is None:
        raise ValueError(
            "unmix_blend > 0 requires booth_bg_color (Linear RGB tuple). "
            "콜로체커 캘리브레이션 결과를 전달하거나 unmix_blend=0으로 설정."
        )

    fg_lin_f32 = np.asarray(fg_lin, dtype=np.float32)
    alpha_f32 = np.asarray(alpha, dtype=np.float32)

    # ── 경로 A: Extrapolation (v1.5 _edge_extend bit-exact) ──────────────────
    solid_mask = (alpha_f32 > SOLID_ALPHA_THRESHOLD).astype(np.float32)
    if solid_mask.sum() < MIN_SOLID_PIXELS:
        # 안쪽 영역 부족 → fg_lin 그대로 반환 (v1.5 동작)
        return fg_lin_f32.copy().astype(fg_lin.dtype, copy=False)

    fg_solid = fg_lin_f32 * solid_mask[..., np.newaxis]
    blur_sigma = max(preset.extend_radius_px * 2, 3)
    fg_pushed = cv2.GaussianBlur(
        fg_solid, ksize=(0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma
    )
    mask_pushed = cv2.GaussianBlur(
        solid_mask, ksize=(0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma
    )

    safe_mask = np.maximum(mask_pushed, EPS)
    fg_extended = fg_pushed / safe_mask[..., np.newaxis]

    blend = np.clip(alpha_f32 / SOLID_ALPHA_THRESHOLD, 0.0, 1.0)[..., np.newaxis]
    fg_extrap_blended = fg_lin_f32 * blend + fg_extended * (1.0 - blend)

    zero_mask = (alpha_f32 < EPS_ALPHA)[..., np.newaxis]
    fg_extrap_blended = np.where(zero_mask, fg_lin_f32, fg_extrap_blended)

    if preset.unmix_blend <= 0.0:
        # Default 경로: v1.5 _edge_extend 동등 출력
        return np.clip(fg_extrap_blended, 0.0, 1.0).astype(np.float32)

    # ── 경로 B: Unmixing + Thin-region branching ─────────────────────────────
    # booth_bg_color 검증은 이미 위에서 완료
    B = np.asarray(preset.booth_bg_color, dtype=np.float32).reshape(1, 1, 3)
    alpha_safe = np.maximum(alpha_f32, preset.alpha_floor)
    fg_unmix = (
        fg_lin_f32 - (1.0 - alpha_f32[..., np.newaxis]) * B
    ) / alpha_safe[..., np.newaxis]
    fg_unmix = np.clip(fg_unmix, 0.0, 1.0)

    unmix_trust = np.clip(
        (alpha_f32 - preset.alpha_floor) / max(1.0 - preset.alpha_floor, EPS),
        0.0,
        1.0,
    )

    # Thin region: 안쪽 두께 < threshold
    binary_alpha = (alpha_f32 > 0.5).astype(np.uint8)
    thickness_map = cv2.distanceTransform(binary_alpha, cv2.DIST_L2, 5)
    thin_region_mask = (alpha_f32 > 0.0) & (
        thickness_map < preset.thin_region_threshold_px
    )

    # Hybrid blend
    # - Thin region: extrap 신뢰 불가 → unmix와 fg_lin 사이만 blend
    w_thin = unmix_trust[..., np.newaxis]
    fg_thin = w_thin * fg_unmix + (1.0 - w_thin) * fg_lin_f32

    # - Non-thin region: extrap이 base, unmix를 unmix_blend 가중치로 add-on
    w_normal = (preset.unmix_blend * unmix_trust)[..., np.newaxis]
    fg_normal = w_normal * fg_unmix + (1.0 - w_normal) * fg_extrap_blended

    fg_combined = np.where(
        thin_region_mask[..., np.newaxis], fg_thin, fg_normal
    )

    return np.clip(fg_combined, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# compose_over (Phase 3 — alpha over)
# ---------------------------------------------------------------------------


def compose_over(
    fg_premul: np.ndarray,
    bg_lin: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Premultiplied alpha over.

    composite = fg_premul + bg_lin * (1 - alpha)

    BG는 fully opaque (alpha=1)이므로 bg_lin 자체가 premul과 동치.
    출력의 alpha는 항상 1.0 (BG가 채워짐), 별도 채널로 반환 안 함.

    Args:
        fg_premul: (H, W, 3) Linear RGB premul.
        bg_lin: (H, W, 3) Linear RGB straight (BG는 fully opaque).
        alpha: (H, W) float [0, 1].

    Returns:
        (H, W, 3) Linear RGB premul.
    """
    fg_premul_f32 = np.asarray(fg_premul, dtype=np.float32)
    bg_lin_f32 = np.asarray(bg_lin, dtype=np.float32)
    alpha_f32 = np.asarray(alpha, dtype=np.float32)
    return fg_premul_f32 + bg_lin_f32 * (1.0 - alpha_f32[..., np.newaxis])


# ---------------------------------------------------------------------------
# light_wrap (Phase 4 — BG bleed onto FG inner edge)
# ---------------------------------------------------------------------------


def light_wrap(
    composite_premul: np.ndarray,
    bg_lin: np.ndarray,
    alpha: np.ndarray,
    preset: LightWrapPreset,
) -> np.ndarray:
    """BG 색이 인물의 안쪽 엣지로 번지는 광학적 효과 (Wright 표준 light wrap).

    매트 안쪽 엣지 (alpha 0.7~1.0의 인물 외곽 띠)에 BG blur 색을 가산하여
    BG의 광선이 인물 외곽에 스며드는 효과 시뮬레이션. 인물이 BG에 자연스럽게
    빛에 둘러싸이는 느낌.

    설계 원칙
    ---------
    - inner band: wrap_band는 alpha 안쪽 띠 한정 (erode-alpha 기반).
      이전 (v1.6 초기 구현)에서는 dilate를 사용해 매트 바깥에 적용했으나,
      이는 outer_halo 효과지 light wrap이 아님. 본 fix에서 정정 (dilate → erode).
    - chroma-aware: 고채도 FG 영역에서는 wrap 약화 (v1.5 _chroma_attenuation).
    - directional (옵션): 광원 방향에 따라 비대칭 shift.

    Args:
        composite_premul: (H, W, 3) Linear RGB premul (compose_over 결과).
        bg_lin: (H, W, 3) Linear RGB straight.
        alpha: (H, W) float [0, 1].
        preset: LightWrapPreset.

    Returns:
        (H, W, 3) Linear RGB premul, [0, 1] clipped. alpha=0 영역은 입력
        composite와 bit-exact 등동 (BG 영역 보호).
    """
    composite_f32 = np.asarray(composite_premul, dtype=np.float32)

    if preset.intensity <= 0.0:
        return composite_f32.copy()

    bg_lin_f32 = np.asarray(bg_lin, dtype=np.float32)
    alpha_f32 = np.asarray(alpha, dtype=np.float32)

    # 1. BG blur (dominant color 수렴)
    sigma = max(preset.width_px / 3.0, 0.1)
    bg_blur = cv2.GaussianBlur(bg_lin_f32, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)

    # 2. Directional shift (옵션)
    if preset.light_direction is not None:
        dx, dy = preset.light_direction
        shift_x = dx * preset.width_px
        shift_y = dy * preset.width_px
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        H, W = bg_blur.shape[:2]
        bg_blur = cv2.warpAffine(
            bg_blur, M, (W, H), borderMode=cv2.BORDER_REFLECT_101
        )

    # 3. Wrap band — distance transform 기반 일방향 falloff (fix2 v2).
    #
    # 매트 외곽으로부터 안쪽으로의 거리(inside_dist)를 직접 측정하여
    # falloff curve를 적용. 이전 (fix2 v1) blur 기반은 양방향 spread로 부작용
    # 발견 (안쪽 spread는 alpha mask로 차단 못 함) → distance transform으로
    # 교체. falloff_softness=0이면 transition_width=1e-6으로 hard step 자동
    # 생성 → 별도 분기 불필요 (F4 erode 결과와 1px 이내 등동).
    #
    # alpha=0 영역에서 inside_dist=0 → wrap_band 분자=soft_radius → clip 후
    # 1.0 가능 → 매트 외곽 보호를 위해 binary alpha mask로 차단 (falloff은
    # distance에서 이미 처리되어 mask는 단순 차단 역할).
    alpha_uint8 = (alpha_f32 * 255).astype(np.uint8)
    inside_dist = cv2.distanceTransform(alpha_uint8, cv2.DIST_L2, 5)

    soft_radius = float(preset.width_px)
    hard_radius = soft_radius * (1.0 - preset.falloff_softness)
    transition_width = max(soft_radius - hard_radius, 1e-6)

    wrap_band = np.clip(
        (soft_radius - inside_dist) / transition_width,
        0.0, 1.0,
    ).astype(np.float32)
    wrap_band = wrap_band * (alpha_f32 > 0.5).astype(np.float32)

    # 4. Chroma attenuation (composite premul을 chroma proxy로 사용)
    if preset.chroma_damp > 0.0:
        chroma_attn = _chroma_attenuation(
            composite_f32, alpha_f32, wrap_band, preset.chroma_damp
        )
    else:
        chroma_attn = 1.0

    # 5. Wrap layer
    wrap_layer = (
        bg_blur * wrap_band[..., np.newaxis] * preset.intensity * chroma_attn
    )

    # 6. Screen blend
    composite_out = composite_f32 + wrap_layer * (
        1.0 - preset.screen_ratio * composite_f32
    )

    return np.clip(composite_out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# outer_halo (Phase 4 fix — BG glow onto matte outer edge, default OFF)
# ---------------------------------------------------------------------------


def outer_halo(
    composite_premul: np.ndarray,
    bg_lin: np.ndarray,
    alpha: np.ndarray,
    preset: OuterHaloPreset,
) -> np.ndarray:
    """BG 광선이 매트 주변 (BG 영역)에 산란되어 빛나는 효과.

    매트 바깥 엣지 (alpha 0.0의 BG 영역 중 매트로부터 width_px 안쪽 띠)에
    BG blur 색을 가산하여 강한 BG 광선이 매트 주변을 흐릿하게 빛나게 하는
    효과 시뮬레이션 (Glow / Halation의 단순 모델).

    light_wrap과 적용 위치가 정반대 (안쪽 vs 바깥쪽). 두 효과는 물리적으로
    다른 현상.

    설계 원칙
    ---------
    - outer band: halo_band는 alpha 바깥 띠 한정 (dilate-alpha 기반).
    - chroma-aware: 고채도 BG 영역에서는 halo 약화 (light_wrap과 동일 헬퍼).
    - default OFF: preset.intensity=0.0이 default. 사용자가 명시적으로
      켜야 적용. 부스 환경에서는 균일한 그레이 BG라 halo가 거의 보이지 않고,
      컬러풀 BG에서만 의미 있는 효과.

    Args:
        composite_premul: (H, W, 3) Linear RGB premul.
        bg_lin: (H, W, 3) Linear RGB straight.
        alpha: (H, W) float [0, 1].
        preset: OuterHaloPreset.

    Returns:
        (H, W, 3) Linear RGB premul, [0, 1] clipped.
    """
    composite_f32 = np.asarray(composite_premul, dtype=np.float32)

    if preset.intensity <= 0.0:
        return composite_f32.copy()  # Identity skip (default OFF)

    bg_lin_f32 = np.asarray(bg_lin, dtype=np.float32)
    alpha_f32 = np.asarray(alpha, dtype=np.float32)

    sigma = max(preset.width_px / 3.0, 0.1)
    bg_blur = cv2.GaussianBlur(bg_lin_f32, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)

    if preset.light_direction is not None:
        dx, dy = preset.light_direction
        shift_x = dx * preset.width_px
        shift_y = dy * preset.width_px
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        H, W = bg_blur.shape[:2]
        bg_blur = cv2.warpAffine(
            bg_blur, M, (W, H), borderMode=cv2.BORDER_REFLECT_101
        )

    kernel = np.ones((preset.width_px * 2 + 1, preset.width_px * 2 + 1), np.uint8)
    alpha_uint8 = (alpha_f32 * 255).astype(np.uint8)
    alpha_dilated = cv2.dilate(alpha_uint8, kernel, iterations=1) / 255.0
    halo_band = np.clip(alpha_dilated - alpha_f32, 0.0, 1.0)

    if preset.chroma_damp > 0.0:
        chroma_attn = _chroma_attenuation(
            composite_f32, alpha_f32, halo_band, preset.chroma_damp
        )
    else:
        chroma_attn = 1.0

    halo_layer = (
        bg_blur * halo_band[..., np.newaxis] * preset.intensity * chroma_attn
    )
    composite_out = composite_f32 + halo_layer * (
        1.0 - preset.screen_ratio * composite_f32
    )

    return np.clip(composite_out, 0.0, 1.0).astype(np.float32)


def _chroma_attenuation(
    img_lin: np.ndarray,
    alpha: np.ndarray,
    wrap_band: np.ndarray,
    chroma_damp: float,
) -> np.ndarray:
    """FG 내부 엣지의 chroma를 기반으로 wrap 감쇠 계산 (v1.5 알고리즘).

    alpha 내부(>0.5)의 erode된 경계 띠에서 chroma proxy 측정 → blur로
    wrap band 영역으로 확산 → 고채도 영역의 wrap intensity를 [0.2, 1.0]
    범위로 감쇠.

    v1.5 _chroma_attenuation에서 입력 이름만 fg_linear → img_lin으로 변경
    (premul composite을 받기 때문). 알고리즘은 동일.
    """
    # FG 내부 엣지의 chroma 측정
    inner_mask = (alpha > 0.5).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inner_eroded = cv2.erode(inner_mask, kernel, iterations=1)
    border_band = np.clip(
        inner_mask.astype(np.float32) - inner_eroded.astype(np.float32),
        0.0,
        1.0,
    )

    # 경계 띠의 chroma proxy
    img_max = img_lin.max(axis=-1)
    img_min = img_lin.min(axis=-1)
    chroma_proxy_raw = (img_max - img_min) / np.maximum(img_max, EPS)

    # border_band 영역의 chroma를 blur하여 wrap band로 확산
    chroma_weighted = chroma_proxy_raw * border_band
    chroma_blur = cv2.GaussianBlur(
        chroma_weighted.astype(np.float32),
        ksize=(0, 0),
        sigmaX=5.0,
        sigmaY=5.0,
    )
    border_blur = cv2.GaussianBlur(
        border_band.astype(np.float32),
        ksize=(0, 0),
        sigmaX=5.0,
        sigmaY=5.0,
    )
    chroma_proxy = chroma_blur / np.maximum(border_blur, EPS)

    chroma_attn = 1.0 - chroma_proxy * chroma_damp * wrap_band
    chroma_attn = np.clip(chroma_attn, 0.2, 1.0)[..., np.newaxis]
    return chroma_attn


# ---------------------------------------------------------------------------
# edge_blend (Phase 4 — matte feathering)
# ---------------------------------------------------------------------------


def edge_blend(
    composite_premul: np.ndarray,
    alpha: np.ndarray,
    preset: EdgeBlendPreset,
) -> tuple[np.ndarray, np.ndarray]:
    """Matte feathering — composite + alpha 동시 blur, alpha 띠 부드러워짐.

    Wright 표준 edge blend (Nuke EdgeBlur). v1.5 _edge_blur와 다름:
    - RGBA 전체 blur (alpha 채널도 blur)
    - inner edge만 (outer wrap band 제외)

    Args:
        composite_premul: (H, W, 3) Linear RGB premul.
        alpha: (H, W) float [0, 1].
        preset: EdgeBlendPreset.

    Returns:
        (composite_blended, alpha_blended). 호출자는 alpha_blended를
        후속 stage (post-processing 등)에 전달.
    """
    composite_f32 = np.asarray(composite_premul, dtype=np.float32)
    alpha_f32 = np.asarray(alpha, dtype=np.float32)

    if preset.blend_px <= 0.0:
        return composite_f32.copy(), alpha_f32.copy()

    # 1. Edge band (inner only, Wright 표준)
    inner_edge = 1.0 - np.abs(alpha_f32 * 2.0 - 1.0)

    # 2. RGBA 합쳐서 blur
    rgba = np.concatenate(
        [composite_f32, alpha_f32[..., np.newaxis]], axis=-1
    )
    rgba_blurred = cv2.GaussianBlur(
        rgba, ksize=(0, 0), sigmaX=preset.blend_px, sigmaY=preset.blend_px
    )
    composite_blurred = rgba_blurred[..., :3]
    alpha_blurred = rgba_blurred[..., 3]

    # 3. 띠 영역에서만 교체
    edge_w = inner_edge[..., np.newaxis]
    composite_out = composite_f32 * (1.0 - edge_w) + composite_blurred * edge_w
    alpha_out = alpha_f32 * (1.0 - inner_edge) + alpha_blurred * inner_edge

    return composite_out.astype(np.float32), alpha_out.astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 3 chain wrapper (Phase 7 compositor용)
# ---------------------------------------------------------------------------


def apply(
    fg_linear: np.ndarray,
    bg_linear: np.ndarray,
    alpha: np.ndarray,
    edge_restore: EdgeColorRestorePreset,
    light_wrap_preset: LightWrapPreset,
    outer_halo_preset: OuterHaloPreset,
    edge_blend_preset: EdgeBlendPreset,
) -> tuple[np.ndarray, np.ndarray]:
    """Stage 3 edge processing chain wrapper. Phase 7 compositor용.

    순서 (phase3_4 §4.1과 동일):
      1. restore_edge_color (despill, straight)
      2. premul 전환 (× alpha)
      3. compose_over
      4. light_wrap
      5. outer_halo (default OFF)
      6. edge_blend (RGBA blur)

    Args:
        fg_linear: (H, W, 3) Linear RGB straight, [0, 1].
        bg_linear: (H, W, 3) Linear RGB straight (BG fully opaque).
        alpha: (H, W) float [0, 1].
        edge_restore: EdgeColorRestorePreset.
        light_wrap_preset: LightWrapPreset.
        outer_halo_preset: OuterHaloPreset.
        edge_blend_preset: EdgeBlendPreset.

    Returns:
        (composite_premul, alpha_out). edge_blend가 alpha를 함께 blur하므로
        alpha_out은 입력 alpha와 다를 수 있음.
    """
    fg_restored = restore_edge_color(fg_linear, alpha, edge_restore)
    fg_premul = fg_restored * alpha[..., np.newaxis]
    composite = compose_over(fg_premul, bg_linear, alpha)
    composite = light_wrap(composite, bg_linear, alpha, light_wrap_preset)
    composite = outer_halo(composite, bg_linear, alpha, outer_halo_preset)
    composite, alpha_out = edge_blend(composite, alpha, edge_blend_preset)
    return composite, alpha_out
