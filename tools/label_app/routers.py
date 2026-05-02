"""routers.py — BG anchor labeling app API endpoints.

이 모듈은 라벨링 앱의 모든 HTTP API를 정의. 측정은 `patch_measure` 모듈
(런타임과 공유), 스키마 검증은 `anchor_preset` 모듈로 위임.
"""

from __future__ import annotations

import functools
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from compositing_proto.core.colorspace import srgb_to_oklab
from compositing_proto.preset.anchor_preset import (
    SCHEMA_VERSION,
    AnchorPatch,
    BgPresetLoadError,
    load_bg_preset,
)
from compositing_proto.preset.patch_measure import (
    aggregate_patches,
    measure_patch,
)


router = APIRouter()


# ---------------------------------------------------------------------------
# Image cache (sRGB → Oklab once per image)
# ---------------------------------------------------------------------------


_HIST_BINS = 256
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


@functools.lru_cache(maxsize=8)
def _load_image_oklab(path: str) -> np.ndarray:
    """경로의 이미지를 sRGB→Oklab 변환 후 캐싱.

    LRU 8장 = 4K BG 약 800MB (운영 OK).
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    srgb = rgb.astype(np.float32) / 255.0
    return srgb_to_oklab(srgb)


@functools.lru_cache(maxsize=8)
def _histogram_for_path(path: str) -> dict:
    """L 히스토그램 (256 bins) + 차원."""
    oklab = _load_image_oklab(path)
    L = oklab[..., 0].flatten()
    counts, edges = np.histogram(L, bins=_HIST_BINS, range=(0.0, 1.0))
    H, W = oklab.shape[:2]
    clip_ratio = float((L > 0.99).mean())
    return {
        "bins": _HIST_BINS,
        "counts": counts.astype(int).tolist(),
        "edges": edges.astype(float).tolist(),
        "width": W,
        "height": H,
        "clip_ratio": clip_ratio,
    }


# ---------------------------------------------------------------------------
# Schemas (request/response)
# ---------------------------------------------------------------------------


class PatchModel(BaseModel):
    type: str
    x: int
    y: int
    r: int | None = None
    w: int | None = None
    h: int | None = None

    def to_anchor_patch(self) -> AnchorPatch:
        return AnchorPatch(
            type=self.type, x=self.x, y=self.y, r=self.r, w=self.w, h=self.h
        )


class MeasureRequest(BaseModel):
    image_path: str
    patches: list[PatchModel]


class SaveRequest(BaseModel):
    label_path: str
    preset: dict = Field(..., description="전체 BgPreset JSON dict")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "schema_version": SCHEMA_VERSION}


@router.get("/browse")
def browse(path: str | None = None) -> dict:
    """폴더 browse — 서브디렉토리 + 이미지 파일.

    path 미지정 시 cwd. 권한 없는 경로는 4xx.
    """
    target = Path(path).expanduser().resolve() if path else Path.cwd().resolve()
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"path not found: {target}")
    if not target.is_dir():
        raise HTTPException(status_code=400, detail=f"not a directory: {target}")

    try:
        entries = sorted(target.iterdir())
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"permission denied: {target}")

    subdirs = []
    images = []
    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            if entry.is_dir():
                subdirs.append(entry.name)
            elif entry.is_file() and entry.suffix.lower() in _IMAGE_EXTS:
                images.append(entry.name)
        except OSError:
            continue

    parent = str(target.parent) if target.parent != target else None
    return {
        "path": str(target),
        "parent": parent,
        "subdirs": subdirs,
        "images": images,
    }


@router.get("/list_bgs")
def list_bgs(dir: str) -> dict:
    """BG 폴더 내 이미지 + JSON 라벨 존재 여부."""
    target = Path(dir).expanduser().resolve()
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=400, detail=f"invalid dir: {target}")

    bgs = []
    for entry in sorted(target.iterdir()):
        if entry.suffix.lower() not in _IMAGE_EXTS:
            continue
        if entry.name.startswith("."):
            continue
        json_path = entry.with_suffix(".json")
        info = {
            "filename": entry.name,
            "path": str(entry.resolve()),
            "has_label": False,
            "label_path": str(json_path.resolve()),
            "white_labeled": False,
            "black_labeled": False,
            "mid_gray_labeled": False,
        }
        if json_path.exists():
            info["has_label"] = True
            try:
                preset = load_bg_preset(json_path)
                if preset is not None:
                    info["white_labeled"] = preset.anchors.white is not None
                    info["black_labeled"] = preset.anchors.black is not None
                    info["mid_gray_labeled"] = preset.anchors.mid_gray is not None
            except BgPresetLoadError:
                # 파일은 있지만 invalid — has_label=True 유지, 라벨 정보는 false
                pass
        bgs.append(info)

    return {"dir": str(target), "bgs": bgs}


@router.get("/load_image")
def load_image(path: str):
    """이미지 raw bytes 반환."""
    target = Path(path).expanduser().resolve()
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"image not found: {target}")
    if target.suffix.lower() not in _IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"not an image: {target}")
    return FileResponse(str(target))


@router.get("/load_preset")
def load_preset(path: str) -> dict:
    """기존 라벨 JSON 로드. 파일 없으면 {preset: null}."""
    target = Path(path).expanduser().resolve()
    if not target.exists():
        return {"preset": None}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"invalid JSON: {exc}")
    return {"preset": raw}


@router.post("/measure_patches")
def measure_patches(req: MeasureRequest) -> dict:
    """patches 좌표 → 측정값.

    이미지는 LRU 캐시 사용. patch가 비어 있어도 빈 aggregate 반환.
    """
    try:
        image_oklab = _load_image_oklab(req.image_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    measurements = []
    for p in req.patches:
        m = measure_patch(image_oklab, p.to_anchor_patch())
        measurements.append(asdict(m))

    # aggregate에 PatchMeasurement 객체를 다시 통과시키기 위해 재구성
    from compositing_proto.preset.patch_measure import PatchMeasurement

    pm_list = [
        PatchMeasurement(**{k: v for k, v in m.items()}) for m in measurements
    ]
    aggregate = aggregate_patches(pm_list)

    return {
        "measurements": measurements,
        "aggregate": aggregate,
    }


@router.post("/save_preset")
def save_preset(req: SaveRequest) -> dict:
    """완성된 JSON 저장. anchor_preset의 schema validation 사전 통과 검증."""
    target = Path(req.label_path).expanduser().resolve()
    if not target.parent.exists():
        raise HTTPException(
            status_code=400,
            detail=f"parent directory missing: {target.parent}",
        )

    # Round-trip validation: 작성 전 schema 검증을 위해 임시 파일로 검증
    import tempfile

    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp:
        json.dump(req.preset, tmp)
        tmp_path = Path(tmp.name)

    try:
        load_bg_preset(tmp_path)  # schema 검증
    except BgPresetLoadError as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"schema validation failed: {exc}")

    try:
        target.write_text(json.dumps(req.preset, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        tmp_path.unlink(missing_ok=True)

    return {"saved": True, "path": str(target)}


@router.get("/histogram")
def histogram(path: str) -> dict:
    """BG L 히스토그램 (256 bins). 캐시됨."""
    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"image not found: {target}")
    try:
        return _histogram_for_path(str(target))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
