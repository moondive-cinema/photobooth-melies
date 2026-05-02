"""label_app router tests via FastAPI TestClient."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from compositing_proto.preset.anchor_preset import SCHEMA_VERSION
from tools.label_app.routers import _histogram_for_path, _load_image_oklab
from tools.label_app.server import create_app


@pytest.fixture
def client():
    return TestClient(create_app())


@pytest.fixture(autouse=True)
def _clear_caches():
    """각 테스트 전에 LRU 캐시 클리어 (tmp_path 재사용 회피)."""
    _load_image_oklab.cache_clear()
    _histogram_for_path.cache_clear()
    yield
    _load_image_oklab.cache_clear()
    _histogram_for_path.cache_clear()


def _write_test_image(path: Path, color: tuple[int, int, int] = (180, 180, 180),
                       size: tuple[int, int] = (200, 200)) -> Path:
    H, W = size
    bgr = np.full((H, W, 3), color, dtype=np.uint8)
    cv2.imwrite(str(path), bgr)
    return path


def _basic_preset_payload(bg_id: str = "test", bg_path: str = "test.jpg") -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "bg_id": bg_id,
        "bg_path": bg_path,
        "anchors": {
            "white": {
                "patches": [{"type": "circle", "x": 100, "y": 100, "r": 30}],
                "L": 0.85, "C": 0.012, "a": -0.003, "b": 0.011,
                "L_std_across_patches": 0.018,
                "source": "manual",
                "verified_at": "2026-05-02T10:00:00Z",
            },
            "black": {
                "patches": [{"type": "box", "x": 50, "y": 50, "w": 40, "h": 40}],
                "L": 0.12, "C": 0.024, "a": 0.005, "b": -0.018,
                "L_std_across_patches": 0.011,
                "source": "manual",
            },
            "mid_gray": None,
        },
        "context": None,
        "composition": None,
    }


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["schema_version"] == SCHEMA_VERSION


# ---------------------------------------------------------------------------
# /browse
# ---------------------------------------------------------------------------


def test_browse_returns_subdirs_and_images(client, tmp_path):
    sub = tmp_path / "subdir"
    sub.mkdir()
    _write_test_image(tmp_path / "a.jpg")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    (tmp_path / ".hidden").touch()

    resp = client.get("/api/browse", params={"path": str(tmp_path)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["path"] == str(tmp_path.resolve())
    assert "subdir" in body["subdirs"]
    assert "a.jpg" in body["images"]
    assert "notes.txt" not in body["images"]
    assert ".hidden" not in body["subdirs"]
    assert body["parent"] is not None


def test_browse_404_on_missing_path(client):
    resp = client.get("/api/browse", params={"path": "/nonexistent_xyz_qqq_path"})
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# /list_bgs
# ---------------------------------------------------------------------------


def test_list_bgs_no_label(client, tmp_path):
    _write_test_image(tmp_path / "alpha.jpg")
    _write_test_image(tmp_path / "beta.png")

    resp = client.get("/api/list_bgs", params={"dir": str(tmp_path)})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["bgs"]) == 2
    for bg in body["bgs"]:
        assert bg["has_label"] is False
        assert bg["white_labeled"] is False
        assert bg["black_labeled"] is False


def test_list_bgs_with_label(client, tmp_path):
    img = _write_test_image(tmp_path / "alpha.jpg")
    label = img.with_suffix(".json")
    label.write_text(json.dumps(_basic_preset_payload(bg_id="alpha", bg_path=str(img))), encoding="utf-8")

    resp = client.get("/api/list_bgs", params={"dir": str(tmp_path)})
    assert resp.status_code == 200
    bg = resp.json()["bgs"][0]
    assert bg["has_label"] is True
    assert bg["white_labeled"] is True
    assert bg["black_labeled"] is True
    assert bg["mid_gray_labeled"] is False


def test_list_bgs_invalid_dir(client):
    resp = client.get("/api/list_bgs", params={"dir": "/nonexistent_xyz_qqq"})
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# /load_image
# ---------------------------------------------------------------------------


def test_load_image_returns_bytes(client, tmp_path):
    img = _write_test_image(tmp_path / "alpha.jpg")
    resp = client.get("/api/load_image", params={"path": str(img)})
    assert resp.status_code == 200
    assert len(resp.content) > 0


def test_load_image_404(client):
    resp = client.get("/api/load_image", params={"path": "/nope.jpg"})
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# /load_preset
# ---------------------------------------------------------------------------


def test_load_preset_returns_null_when_missing(client, tmp_path):
    resp = client.get("/api/load_preset", params={"path": str(tmp_path / "missing.json")})
    assert resp.status_code == 200
    assert resp.json()["preset"] is None


def test_load_preset_returns_payload(client, tmp_path):
    p = tmp_path / "alpha.json"
    payload = _basic_preset_payload()
    p.write_text(json.dumps(payload), encoding="utf-8")

    resp = client.get("/api/load_preset", params={"path": str(p)})
    assert resp.status_code == 200
    assert resp.json()["preset"]["schema_version"] == SCHEMA_VERSION


# ---------------------------------------------------------------------------
# /measure_patches
# ---------------------------------------------------------------------------


def test_measure_patches_circle_and_box(client, tmp_path):
    img = _write_test_image(tmp_path / "flat.jpg", color=(127, 127, 127))
    body = {
        "image_path": str(img),
        "patches": [
            {"type": "circle", "x": 100, "y": 100, "r": 20},
            {"type": "box", "x": 30, "y": 30, "w": 40, "h": 40},
        ],
    }
    resp = client.post("/api/measure_patches", json=body)
    assert resp.status_code == 200
    out = resp.json()
    assert len(out["measurements"]) == 2
    for m in out["measurements"]:
        assert "L" in m and "C" in m and "a" in m and "b" in m
        assert m["pixel_count"] > 0
    assert "L_std_across_patches" in out["aggregate"]


def test_measure_patches_image_not_found(client):
    body = {"image_path": "/nope.jpg", "patches": []}
    resp = client.post("/api/measure_patches", json=body)
    assert resp.status_code == 404


def test_measure_patches_empty_returns_zero_aggregate(client, tmp_path):
    img = _write_test_image(tmp_path / "f.jpg")
    body = {"image_path": str(img), "patches": []}
    resp = client.post("/api/measure_patches", json=body)
    assert resp.status_code == 200
    out = resp.json()
    assert out["measurements"] == []
    assert out["aggregate"]["L"] == 0.0


# ---------------------------------------------------------------------------
# /save_preset
# ---------------------------------------------------------------------------


def test_save_preset_writes_json(client, tmp_path):
    label_path = tmp_path / "alpha.json"
    body = {
        "label_path": str(label_path),
        "preset": _basic_preset_payload(),
    }
    resp = client.post("/api/save_preset", json=body)
    assert resp.status_code == 200
    assert label_path.exists()
    saved = json.loads(label_path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == SCHEMA_VERSION


def test_save_preset_rejects_invalid_schema(client, tmp_path):
    label_path = tmp_path / "alpha.json"
    bad_payload = _basic_preset_payload()
    bad_payload["schema_version"] = "0.1.0"  # 비호환
    body = {"label_path": str(label_path), "preset": bad_payload}
    resp = client.post("/api/save_preset", json=body)
    assert resp.status_code == 400


def test_save_preset_missing_parent_dir(client):
    body = {
        "label_path": "/nonexistent_xyz/alpha.json",
        "preset": _basic_preset_payload(),
    }
    resp = client.post("/api/save_preset", json=body)
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# /histogram
# ---------------------------------------------------------------------------


def test_histogram_basic(client, tmp_path):
    img = _write_test_image(tmp_path / "h.jpg")
    resp = client.get("/api/histogram", params={"path": str(img)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["bins"] == 256
    assert len(body["counts"]) == 256
    assert body["width"] == 200
    assert body["height"] == 200
    assert "clip_ratio" in body


def test_histogram_404(client):
    resp = client.get("/api/histogram", params={"path": "/nope.jpg"})
    assert resp.status_code == 404
