"""anchor_preset.py — BG anchor preset JSON 스키마 + loader.

라벨링 앱이 출력하는 contract. v1.6.0 schema (v1.7 DL 호환 구조).

Schema notes (v4 → v1.6):
- AnchorEntry에 source/confidence/predicted_at/verified_at 4개 필드 추가
  (모두 v1.7 DL 예측 + 검수 워크플로 호환용. v1.6에서는 source="manual",
  나머지는 None).
- labeled_at → verified_at 리네임. loader는 둘 다 허용 (silent backward compat).
- BgPresetAnchors에 mid_gray 필드 추가 (optional, default None).
  v1.6 알고리즘은 무시. 향후 키커브 분석/density 모드에서 활용 가능.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.6.0"


@dataclass(frozen=True)
class AnchorPatch:
    """단일 patch 좌표 (재계산 가능성 확보용).

    type="circle"이면 (x, y, r), type="box"이면 (x, y, w, h) 사용.
    좌표는 원본 이미지 픽셀 단위.
    """

    type: str
    x: int
    y: int
    r: int | None = None
    w: int | None = None
    h: int | None = None


@dataclass(frozen=True)
class AnchorEntry:
    """단일 anchor (white / black / mid_gray)의 라벨 결과.

    v1.7 호환 필드 (source/confidence/predicted_at/verified_at) 포함.
    v1.6에서는 source="manual", 나머지는 None.
    """

    patches: list[AnchorPatch]
    L: float
    C: float
    a: float
    b: float
    L_std_across_patches: float
    source: str = "manual"
    confidence: float | None = None
    predicted_at: str | None = None
    verified_at: str | None = None


@dataclass(frozen=True)
class BgPresetAnchors:
    """BG의 anchor entries.

    mid_gray는 v1.6에서는 모든 알고리즘이 무시 (default None). 향후 활용용
    데이터 수집 슬롯.
    """

    white: AnchorEntry | None = None
    black: AnchorEntry | None = None
    mid_gray: AnchorEntry | None = None


@dataclass(frozen=True)
class BgPreset:
    """BG preset JSON 전체."""

    schema_version: str
    bg_id: str
    bg_path: str
    anchors: BgPresetAnchors
    context: dict | None = None        # 향후 확장 (v1.6에서는 null)
    composition: dict | None = None    # 향후 확장 (v1.6에서는 null)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class BgPresetLoadError(ValueError):
    """Preset 파싱/검증 실패."""


_VALID_SOURCES = ("manual", "dl_predicted", "dl_verified", "dl_modified")


def load_bg_preset(path: Path) -> BgPreset | None:
    """BG preset JSON 로드. 파일 없으면 None."""
    if not path.exists():
        return None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BgPresetLoadError(f"invalid JSON in {path}: {exc}") from exc

    schema = raw.get("schema_version")
    if schema != SCHEMA_VERSION:
        raise BgPresetLoadError(
            f"unsupported schema_version {schema!r} in {path} "
            f"(expected {SCHEMA_VERSION!r})"
        )

    for required in ("bg_id", "bg_path", "anchors"):
        if required not in raw:
            raise BgPresetLoadError(f"missing required field {required!r} in {path}")

    anchors_raw = raw["anchors"]
    if not isinstance(anchors_raw, dict):
        raise BgPresetLoadError(f"'anchors' must be an object in {path}")

    return BgPreset(
        schema_version=raw["schema_version"],
        bg_id=raw["bg_id"],
        bg_path=raw["bg_path"],
        anchors=BgPresetAnchors(
            white=_parse_anchor_entry(anchors_raw.get("white"), path, "white"),
            black=_parse_anchor_entry(anchors_raw.get("black"), path, "black"),
            mid_gray=_parse_anchor_entry(anchors_raw.get("mid_gray"), path, "mid_gray"),
        ),
        context=raw.get("context"),
        composition=raw.get("composition"),
    )


def _parse_anchor_entry(
    raw: dict | None, source: Path, label: str
) -> AnchorEntry | None:
    """anchors.{white|black|mid_gray} 단일 entry 파싱."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise BgPresetLoadError(f"anchors.{label!r} must be an object in {source}")

    for required in ("patches", "L", "a", "b"):
        if required not in raw:
            raise BgPresetLoadError(
                f"anchors.{label!r}.{required!r} missing in {source}"
            )

    patches_raw = raw["patches"]
    if not isinstance(patches_raw, list):
        raise BgPresetLoadError(
            f"anchors.{label!r}.patches must be an array in {source}"
        )

    patches = [_parse_patch(p, source, label, i) for i, p in enumerate(patches_raw)]

    src_value = raw.get("source", "manual")
    if src_value not in _VALID_SOURCES:
        raise BgPresetLoadError(
            f"anchors.{label!r}.source {src_value!r} invalid "
            f"(expected one of {_VALID_SOURCES}) in {source}"
        )

    # labeled_at → verified_at backward compat (silent)
    verified_at = raw.get("verified_at")
    if verified_at is None:
        verified_at = raw.get("labeled_at")

    return AnchorEntry(
        patches=patches,
        L=float(raw["L"]),
        C=float(raw.get("C", 0.0)),
        a=float(raw["a"]),
        b=float(raw["b"]),
        L_std_across_patches=float(raw.get("L_std_across_patches", 0.0)),
        source=src_value,
        confidence=raw.get("confidence"),
        predicted_at=raw.get("predicted_at"),
        verified_at=verified_at,
    )


def _parse_patch(raw: dict, source: Path, label: str, idx: int) -> AnchorPatch:
    if not isinstance(raw, dict):
        raise BgPresetLoadError(
            f"anchors.{label}.patches[{idx}] must be an object in {source}"
        )

    ptype = raw.get("type")
    if ptype not in ("circle", "box"):
        raise BgPresetLoadError(
            f"anchors.{label}.patches[{idx}].type must be 'circle' or 'box' "
            f"(got {ptype!r}) in {source}"
        )

    for required in ("x", "y"):
        if required not in raw:
            raise BgPresetLoadError(
                f"anchors.{label}.patches[{idx}].{required} missing in {source}"
            )

    if ptype == "circle":
        if "r" not in raw:
            raise BgPresetLoadError(
                f"anchors.{label}.patches[{idx}].r missing for circle in {source}"
            )
        return AnchorPatch(type="circle", x=int(raw["x"]), y=int(raw["y"]), r=int(raw["r"]))

    # box
    if "w" not in raw or "h" not in raw:
        raise BgPresetLoadError(
            f"anchors.{label}.patches[{idx}].w/h missing for box in {source}"
        )
    return AnchorPatch(
        type="box", x=int(raw["x"]), y=int(raw["y"]),
        w=int(raw["w"]), h=int(raw["h"]),
    )
