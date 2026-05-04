"""degrain.py — Pre-Stage degrain placeholder (v1.6 Phase 7).

BG/FG에서 grain residual을 분리해 Stage 1 측정의 신호 대 잡음 비를 개선하고,
Phase 6 grain 재합성에 쓸 grain plate를 노출.

v1.6은 placeholder — `enabled=False` 또는 `method="none"`일 때 identity로 동작
하며 residual은 zeros. 알고리즘 본 구현은 Phase 6 또는 v1.7+에서 진행
(spec §2.9, §4.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


# ---------------------------------------------------------------------------
# Preset and grain plate
# ---------------------------------------------------------------------------


@dataclass
class DegrainPreset:
    """Pre-Stage degrain. v1.6 placeholder — identity by default.

    `enabled=True`이면서 `method != "none"`이면 NotImplementedError.
    """

    enabled: bool = False
    method: Literal["none", "bilateral", "wavelet", "nlm"] = "none"

    bg_strength: float = 0.0
    fg_strength: float = 0.0


@dataclass
class GrainPlate:
    """Grain residual 또는 외부 grain template.

    Phase 6 post-processing.grain이 사용. v1.6 placeholder는 zeros residual.

    source:
      - "bg_extracted": degrain.extract_bg() 산출
      - "fg_extracted": degrain.extract_fg() 산출
      - "external":     사용자 로드 grain template
      - "synthetic":    procedural grain
    """

    residual: np.ndarray
    source: Literal["bg_extracted", "fg_extracted", "external", "synthetic"]
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Public API (placeholder)
# ---------------------------------------------------------------------------


def extract_bg(
    bg: np.ndarray, preset: DegrainPreset
) -> tuple[np.ndarray, GrainPlate]:
    """BG에서 grain residual 분리.

    v1.6 placeholder: enabled=False 또는 method="none" → (bg, zeros plate).

    Returns:
        (clean_bg, grain_plate). placeholder 경로에서는 clean_bg가 입력 bg와
        동일 객체 (identity, byte-level).
    """
    if not preset.enabled or preset.method == "none":
        return bg, GrainPlate(
            residual=np.zeros_like(bg),
            source="bg_extracted",
            metadata={"placeholder": True},
        )
    raise NotImplementedError(
        "Degrain algorithm not implemented in v1.6 — Phase 6 or v1.7+. "
        f"Got method={preset.method!r}, enabled={preset.enabled}."
    )


def extract_fg(
    fg: np.ndarray, alpha: np.ndarray, preset: DegrainPreset
) -> tuple[np.ndarray, GrainPlate]:
    """FG에서 grain residual 분리. alpha mask로 fg 영역만 측정 (v1.7+).

    v1.6 placeholder: enabled=False 또는 method="none" → (fg, zeros plate).
    """
    # alpha 인자는 v1.7+ 알고리즘이 사용 — placeholder에서는 받기만 함
    del alpha
    if not preset.enabled or preset.method == "none":
        return fg, GrainPlate(
            residual=np.zeros_like(fg),
            source="fg_extracted",
            metadata={"placeholder": True},
        )
    raise NotImplementedError(
        "Degrain algorithm not implemented in v1.6 — Phase 6 or v1.7+. "
        f"Got method={preset.method!r}, enabled={preset.enabled}."
    )
