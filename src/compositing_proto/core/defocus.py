"""defocus.py — Stage 3 intra-stage defocus placeholder (v1.6 Phase 7).

BG/FG defocus를 통합한 단일 모듈. 워크플로우: 촬영 시 deep focus → 후반에서
shallow focus 시뮬레이션. edge_processing 직전에 적용 (spec §2.7, §2.8, §4.3).

v1.6은 placeholder — `enabled=False` 또는 `method="none"`일 때 입력 그대로 반환.
실제 알고리즘 (Gaussian/lens blur, depth 기반 spatially-varying blur 등)은
v1.7+에서 진행.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


# ---------------------------------------------------------------------------
# Preset
# ---------------------------------------------------------------------------


@dataclass
class DefocusPreset:
    """Stage 3 ìê· defocus. v1.6 placeholder — identity by default.

    Workflow: 촬영 deep focus → 후반 shallow focus 시뮬레이션.
    실제 알고리즘은 v1.7+에서 (Gaussian, depth-based lens blur 등).
    """

    enabled: bool = False

    # BG defocus
    bg_method: Literal["none", "gaussian", "lens_blur"] = "none"
    bg_strength: float = 0.0

    # FG defocus (인물 부분 OOF)
    fg_method: Literal["none", "depth_based", "semantic"] = "none"
    fg_strength: float = 0.0
    fg_focus_plane: float = 0.5

    # 공통 (v1.7+)
    aperture_shape: Literal["circular", "hexagonal", "octagonal"] = "circular"
    bokeh_highlight_boost: float = 0.0


# ---------------------------------------------------------------------------
# Public API (placeholder)
# ---------------------------------------------------------------------------


def apply_bg(
    bg_linear: np.ndarray,
    preset: DefocusPreset,
    depth_map: np.ndarray | None = None,
) -> np.ndarray:
    """BG defocus. v1.6 placeholder → identity.

    depth_map 인자는 v1.7+ 알고리즘이 사용 (placeholder는 무시).
    """
    del depth_map
    if not preset.enabled or preset.bg_method == "none":
        return bg_linear
    raise NotImplementedError(
        "BG defocus algorithm not implemented in v1.6 — v1.7+. "
        f"Got bg_method={preset.bg_method!r}, enabled={preset.enabled}."
    )


def apply_fg(
    fg_linear: np.ndarray,
    alpha: np.ndarray,
    preset: DefocusPreset,
    depth_map: np.ndarray | None = None,
) -> np.ndarray:
    """FG defocus (인물 일부 OOF — 머리카락 등, 옷 가장자리). v1.6 placeholder → identity.

    alpha, depth_map은 v1.7+ 알고리즘이 사용 (placeholder는 무시).
    """
    del alpha, depth_map
    if not preset.enabled or preset.fg_method == "none":
        return fg_linear
    raise NotImplementedError(
        "FG defocus algorithm not implemented in v1.6 — v1.7+. "
        f"Got fg_method={preset.fg_method!r}, enabled={preset.enabled}."
    )
