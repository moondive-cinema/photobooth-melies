"""
comp_dev_server.py — Compositing Pipeline Developer Tool (Backend)

합성 파이프라인의 각 단계를 시각적으로 검증하기 위한 개발용 웹 서버.
FastAPI + uvicorn으로 실행, static/comp_dev.html 프론트엔드 서빙.

실행 (프로젝트 루트에서):
    uv sync --extra dev
    uv run python tools/comp_dev_server.py

    또는:
    cd tools && uv run uvicorn comp_dev_server:app --reload --port 8910
"""

from __future__ import annotations
import io, base64, json, traceback
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import cv2

from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ── Pipeline imports (graceful fallback if modules missing) ──────────────────

PIPELINE_AVAILABLE = False
try:
    from compositing_proto.core.colorspace import (
        srgb_to_linear, linear_to_srgb, srgb_to_oklab, oklab_to_srgb
    )
    from compositing_proto.core.tone_curve import ToneCurvePreset, apply_tone_curve
    from compositing_proto.core.saturation import SaturationPreset, apply_saturation
    from compositing_proto.core.ambient_adapt import AmbientPreset, apply_ambient
    from compositing_proto.core.edge_processing import LightWrapPreset, apply_light_wrap
    from compositing_proto.core.skin_adapt import SkinAdaptPreset, apply_skin_adapt
    from compositing_proto.core.finishing import FinishingPreset, apply_grain, apply_zone_lut
    from compositing_proto.core.booth_config import BoothConfig
    from compositing_proto.core.compositor import (
        CompositingPipeline, CompositePreset, QCResult
    )
    PIPELINE_AVAILABLE = True
    print("✅ Pipeline modules loaded")
except ImportError as e:
    print(f"⚠️  Pipeline modules not found ({e}). Running in standalone mode.")


# ── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(title="Compositing Pipeline Dev Tool")


def _default_preset() -> dict:
    """기본 프리셋 (JSON 직렬화 가능한 dict)."""
    return {
        "skin_damping": 0.4,
        "tone_curve": {
            "type": "A",
            "anchors": [[0, 8], [64, 50], [128, 115], [192, 190], [255, 248]],
            "contrast_preserve": 0.7,
            "bg_ev_offset": 0.015,
            "bg_shadow_lift": 0.08,
            "bg_highlight_rolloff": 0.0,
            "bg_influence": 0.6,
        },
        "saturation": {
            "shadow_scale": 0.65, "midtone_scale": 0.85, "highlight_scale": 1.0,
            "skin_protection": 0.6,
            "bg_shadow_scale": 1.0, "bg_midtone_scale": 1.0, "bg_highlight_scale": 1.0,
            "bg_influence": 0.0,
        },
        "ambient_adaptation": {
            "sky": {"a": -0.012, "b": -0.018},
            "ground": {"a": 0.025, "b": 0.038},
            "side_L": None, "side_R": None,
            "strength_shadow": 0.75, "strength_midtone": 0.25, "strength_highlight": 0.0,
            "region": {
                "skin_sky": 0.70, "nonskin_sky": 1.00, "hair_sky": 1.20,
                "skin_ground": 0.45, "nonskin_ground": 1.00, "hair_ground": 0.60,
            },
        },
        "skin_adapt": {
            "L_target": 0.50, "L_influence": 0.12,
            "C_min": 0.06, "C_max": 0.18,
            "C_clamp_strength": 0.50, "influence": 0.70,
        },
        "light_wrap": {
            "width_px": 8, "intensity": 0.3, "edge_blur_px": 0.8,
            "screen_ratio": 0.65, "chroma_damp": 0.40,
            "light_direction": None,
            "bleed_intensity": 0.0, "bleed_radius_px": 4, "bleed_skin_damp": 0.6,
        },
        "finishing": {
            "grain_enabled": False, "grain_strength": 0.6,
            "grain_fg_only": True, "grain_luminance_only": True,
            "zone_lut_enabled": False,
            "shadow_anchors": None, "highlight_anchors": None,
            "zone_lut_influence": 0.8,
        },
        "layers_enabled": {
            "tone_curve": True,
            "saturation": True,
            "ambient": True,
            "skin_adapt": True,
            "light_wrap": True,
            "grain": False,
            "zone_lut": False,
        },
    }


# 세션 상태 (단일 사용자 개발 도구이므로 글로벌 상태 OK)
_state = {
    "fg_srgb": None,
    "bg_srgb": None,
    "alpha": None,
    "skin_mask": None,
    "hair_mask": None,
    "preset": _default_preset(),
    "intermediates": {},
    "qc": None,
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _img_to_base64(arr: np.ndarray, fmt: str = "PNG") -> str:
    """float32 [0,1] HxWx3 or HxW → base64 data URI."""
    if arr.ndim == 2:
        arr = np.stack([arr]*3, axis=-1)
    img_u8 = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    pil = Image.fromarray(img_u8)
    buf = io.BytesIO()
    pil.save(buf, format=fmt, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/{fmt.lower()};base64,{b64}"


def _read_upload(file_bytes: bytes, mode: str = "RGB") -> np.ndarray:
    """업로드된 바이트 → float32 numpy array."""
    pil = Image.open(io.BytesIO(file_bytes)).convert(mode)
    arr = np.array(pil).astype(np.float32) / 255.0
    return arr


def _generate_skin_mask(fg: np.ndarray) -> np.ndarray:
    """간이 스킨 마스크 생성 (YCrCb 기반). 실제 운영에서는 MediaPipe 사용."""
    fg_u8 = (np.clip(fg, 0, 1) * 255).astype(np.uint8)
    ycrcb = cv2.cvtColor(fg_u8, cv2.COLOR_RGB2YCrCb)
    # 스킨톤 범위 (대략적)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=3)
    return (mask.astype(np.float32) / 255.0)


# ── Standalone compositing (pipeline 모듈 없이도 동작) ───────────────────────

def _run_standalone(
    fg: np.ndarray, bg: np.ndarray, alpha: np.ndarray,
    skin_mask: np.ndarray, preset: dict, layers: dict,
) -> dict:
    """파이프라인 모듈 없이 기본 합성만 수행. 레이어별 bypass 지원."""
    intermediates = {}
    intermediates["00_fg"] = _img_to_base64(fg)
    intermediates["01_bg"] = _img_to_base64(bg)
    intermediates["02_alpha"] = _img_to_base64(alpha)
    intermediates["02_skin_mask"] = _img_to_base64(skin_mask)

    # 간이 합성: alpha over
    a3 = alpha[..., np.newaxis]
    composite = fg * a3 + bg * (1.0 - a3)
    intermediates["06_composite"] = _img_to_base64(composite)

    return {
        "result": _img_to_base64(composite),
        "intermediates": intermediates,
        "qc": {"skin_delta_e": 0, "skin_hue_drift_deg": 0,
               "clipping_ratio": 0, "alpha_edge_noise": 0, "passed": True},
        "mode": "standalone",
    }


def _run_pipeline(
    fg: np.ndarray, bg: np.ndarray, alpha: np.ndarray,
    skin_mask: np.ndarray, preset: dict, layers: dict,
    hair_mask: Optional[np.ndarray] = None,
) -> dict:
    """실제 파이프라인 실행 + 레이어별 on/off 지원."""
    if not PIPELINE_AVAILABLE:
        return _run_standalone(fg, bg, alpha, skin_mask, preset, layers)

    try:
        p = CompositePreset.from_dict(preset)
        # 레이어 비활성화 시 해당 프리셋을 identity로 설정
        if not layers.get("tone_curve", True):
            p.tone_curve.anchors = [[0,0],[64,64],[128,128],[192,192],[255,255]]
            p.tone_curve.bg_influence = 0.0
        if not layers.get("saturation", True):
            p.saturation.shadow_scale = 1.0
            p.saturation.midtone_scale = 1.0
            p.saturation.highlight_scale = 1.0
        if not layers.get("ambient", True):
            p.ambient_adaptation = AmbientPreset()
        if not layers.get("skin_adapt", True):
            p.skin_adapt.influence = 0.0
        if not layers.get("light_wrap", True):
            p.light_wrap.intensity = 0.0
            p.light_wrap.bleed_intensity = 0.0

        p.finishing.grain_enabled = layers.get("grain", False)
        p.finishing.zone_lut_enabled = layers.get("zone_lut", False)

        pipeline = CompositingPipeline(p)
        result, qc, inters = pipeline.run(
            fg, bg, alpha, skin_mask, hair_mask=hair_mask, debug=True,
        )

        # intermediates를 base64로 변환
        intermediates = {}
        for k, v in inters.items():
            if isinstance(v, np.ndarray):
                intermediates[k] = _img_to_base64(v)
            elif isinstance(v, dict):
                intermediates[k] = v

        return {
            "result": _img_to_base64(result),
            "intermediates": intermediates,
            "qc": {
                "skin_delta_e": qc.skin_delta_e,
                "skin_hue_drift_deg": qc.skin_hue_drift_deg,
                "clipping_ratio": qc.clipping_ratio,
                "alpha_edge_noise": qc.alpha_edge_noise,
                "passed": qc.passed,
                "matte_warning": qc.matte_warning,
            },
            "mode": "pipeline",
        }
    except Exception as e:
        traceback.print_exc()
        # 폴백: standalone 합성
        result = _run_standalone(fg, bg, alpha, skin_mask, preset, layers)
        result["error"] = str(e)
        return result


# ── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    html_path = Path(__file__).parent / "static" / "comp_dev.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>static/comp_dev.html not found</h1>", status_code=404)


@app.post("/api/upload")
async def upload_images(
    fg: UploadFile = File(...),
    bg: UploadFile = File(...),
    alpha: Optional[UploadFile] = File(None),
    skin_mask: Optional[UploadFile] = File(None),
):
    """FG, BG, 선택적 alpha/skin_mask 업로드."""
    fg_arr = _read_upload(await fg.read(), "RGB")
    bg_arr = _read_upload(await bg.read(), "RGB")

    # BG 리사이즈 → FG 크기로
    if bg_arr.shape[:2] != fg_arr.shape[:2]:
        bg_pil = Image.fromarray((bg_arr*255).astype(np.uint8))
        bg_pil = bg_pil.resize((fg_arr.shape[1], fg_arr.shape[0]), Image.Resampling.LANCZOS)
        bg_arr = np.array(bg_pil).astype(np.float32) / 255.0

    # Alpha
    if alpha:
        alpha_arr = _read_upload(await alpha.read(), "L")
    else:
        # alpha 없으면 1.0 (전체 불투명)
        alpha_arr = np.ones(fg_arr.shape[:2], dtype=np.float32)

    # Skin mask
    if skin_mask:
        skin_arr = _read_upload(await skin_mask.read(), "L")
    else:
        skin_arr = _generate_skin_mask(fg_arr)

    _state["fg_srgb"] = fg_arr
    _state["bg_srgb"] = bg_arr
    _state["alpha"] = alpha_arr
    _state["skin_mask"] = skin_arr

    return JSONResponse({
        "status": "ok",
        "fg_shape": list(fg_arr.shape),
        "bg_shape": list(bg_arr.shape),
        "has_alpha": alpha is not None,
        "has_skin_mask": skin_mask is not None,
        "fg_preview": _img_to_base64(fg_arr),
        "bg_preview": _img_to_base64(bg_arr),
        "alpha_preview": _img_to_base64(alpha_arr),
        "skin_preview": _img_to_base64(skin_arr),
    })


@app.post("/api/process")
async def process():
    """현재 상태로 파이프라인 실행."""
    if _state["fg_srgb"] is None or _state["bg_srgb"] is None:
        return JSONResponse({"error": "이미지를 먼저 업로드하세요"}, status_code=400)

    result = _run_pipeline(
        _state["fg_srgb"], _state["bg_srgb"],
        _state["alpha"], _state["skin_mask"],
        _state["preset"], _state["preset"].get("layers_enabled", {}),
        _state.get("hair_mask"),
    )
    _state["intermediates"] = result.get("intermediates", {})
    _state["qc"] = result.get("qc")
    return JSONResponse(result)


@app.get("/api/preset")
async def get_preset():
    return JSONResponse(_state["preset"])


@app.put("/api/preset")
async def update_preset(request: Request):
    """프리셋 부분 업데이트 (deep merge)."""
    data = await request.json()
    def _merge(base, update):
        for k, v in update.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                _merge(base[k], v)
            else:
                base[k] = v
    _merge(_state["preset"], data)
    return JSONResponse({"status": "ok", "preset": _state["preset"]})


@app.get("/api/status")
async def status():
    return JSONResponse({
        "pipeline_available": PIPELINE_AVAILABLE,
        "images_loaded": _state["fg_srgb"] is not None,
        "has_result": len(_state.get("intermediates", {})) > 0,
    })


# ── Static files ─────────────────────────────────────────────────────────────

static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("🎨 Compositing Pipeline Dev Tool")
    print(f"   Pipeline: {'✅ Available' if PIPELINE_AVAILABLE else '⚠️ Standalone mode'}")
    print(f"   Open: http://localhost:8910")
    uvicorn.run(app, host="0.0.0.0", port=8910)
