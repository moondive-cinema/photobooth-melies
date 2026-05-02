"""Sanity tests for BG/FG anchor resolvers (Phase 2-A v4)."""

import json
from pathlib import Path

import numpy as np
import pytest

from compositing_proto.core.color_analysis import BgColorAnalysis, FgColorAnalysis
from compositing_proto.preset.anchor_preset import (
    SCHEMA_VERSION,
    BgPresetLoadError,
    load_bg_preset,
)
from compositing_proto.preset.bg_anchor_resolver import resolve_bg_anchors
from compositing_proto.preset.fg_anchor_resolver import resolve_fg_anchors


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bg_oklab(L_value: float = 0.5, shape: tuple[int, int] = (200, 200)) -> np.ndarray:
    rng = np.random.default_rng(0)
    arr = np.zeros((*shape, 3), dtype=np.float32)
    arr[..., 0] = L_value + rng.normal(0, 0.05, size=shape).astype(np.float32)
    return arr


def _make_bg_an(
    cast_a=0.0, cast_b=0.0, cast_confidence=0.9,
    L_black=0.05, L_mid=0.5, L_white=0.95,
) -> BgColorAnalysis:
    return BgColorAnalysis(
        cast_a=cast_a, cast_b=cast_b, cast_confidence=cast_confidence,
        L_black=L_black, L_shadow=0.25, L_mid=L_mid, L_highlight=0.75, L_white=L_white,
        chroma_variance=0.001,
        ambient_cast_a=0.0, ambient_cast_b=0.0, ambient_confidence=0.9,
        direct_cast_a=float("nan"), direct_cast_b=float("nan"), direct_confidence=0.0,
        shadow_r=0.0, shadow_g=0.0, shadow_b=0.0,
        midtone_r=0.5, midtone_g=0.5, midtone_b=0.5,
        highlight_r=1.0, highlight_g=1.0, highlight_b=1.0,
    )


def _make_fg_an(L_black=0.10, L_mid=0.50, L_white=0.90) -> FgColorAnalysis:
    return FgColorAnalysis(
        L_black=L_black, L_shadow=0.25, L_mid=L_mid, L_highlight=0.75, L_white=L_white,
    )


def _write_preset(tmp_path: Path, white: dict | None = None, black: dict | None = None,
                  schema_version: str = SCHEMA_VERSION) -> Path:
    payload = {
        "schema_version": schema_version,
        "bg_id": "test_bg",
        "bg_path": "data/bg/test.jpg",
        "anchors": {"white": white, "black": black},
        "context": None,
        "composition": None,
    }
    p = tmp_path / "preset.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def _basic_white_anchor(L: float = 0.85) -> dict:
    return {
        "patches": [{"type": "circle", "x": 100, "y": 100, "r": 30}],
        "L": L, "C": 0.012, "a": -0.003, "b": 0.011,
        "L_std_across_patches": 0.018,
        "labeled_at": "2026-04-30T18:00:00Z",
    }


def _basic_black_anchor(L: float = 0.12) -> dict:
    return {
        "patches": [{"type": "box", "x": 50, "y": 50, "w": 40, "h": 40}],
        "L": L, "C": 0.024, "a": 0.005, "b": -0.018,
        "L_std_across_patches": 0.011,
    }  # labeled_at 누락 (optional 검증)


# ---------------------------------------------------------------------------
# BG resolver
# ---------------------------------------------------------------------------


def test_bg_resolver_uses_label_when_present(tmp_path):
    """라벨 있는 BG: 라벨 그대로 사용, source='labeled'."""
    preset_path = _write_preset(
        tmp_path,
        white=_basic_white_anchor(L=0.85),
        black=_basic_black_anchor(L=0.12),
    )
    bg_oklab = _make_bg_oklab()
    bg_an = _make_bg_an()
    anchors = resolve_bg_anchors(bg_oklab, bg_an, preset_path=preset_path)

    assert anchors.L_white == 0.85
    assert anchors.L_black == 0.12
    assert anchors.white_source == "labeled"
    assert anchors.black_source == "labeled"
    assert abs(anchors.white_a - (-0.003)) < 1e-6
    assert abs(anchors.white_b - 0.011) < 1e-6


def test_bg_resolver_falls_back_when_no_preset():
    """preset_path=None: 모두 estimator."""
    bg_oklab = _make_bg_oklab(L_value=0.5)
    bg_an = _make_bg_an()
    anchors = resolve_bg_anchors(bg_oklab, bg_an, preset_path=None)

    assert anchors.white_source == "estimated"
    assert anchors.black_source == "estimated"
    assert 0.0 < anchors.L_black < anchors.L_mid < anchors.L_white < 1.0


def test_bg_resolver_handles_partial_label_white_only(tmp_path):
    """white만 라벨, black은 fallback."""
    preset_path = _write_preset(
        tmp_path,
        white=_basic_white_anchor(L=0.88),
        black=None,
    )
    bg_oklab = _make_bg_oklab()
    bg_an = _make_bg_an()
    anchors = resolve_bg_anchors(bg_oklab, bg_an, preset_path=preset_path)

    assert anchors.L_white == 0.88
    assert anchors.white_source == "labeled"
    assert anchors.black_source == "estimated"


def test_bg_resolver_records_source_correctly(tmp_path):
    """black만 라벨된 케이스도 source 정확히 기록."""
    preset_path = _write_preset(
        tmp_path,
        white=None,
        black=_basic_black_anchor(L=0.08),
    )
    bg_oklab = _make_bg_oklab()
    bg_an = _make_bg_an()
    anchors = resolve_bg_anchors(bg_oklab, bg_an, preset_path=preset_path)

    assert anchors.L_black == 0.08
    assert anchors.black_source == "labeled"
    assert anchors.white_source == "estimated"


def test_bg_resolver_degenerate_fallback_when_estimate_breaks_monotonic(tmp_path):
    """estimator가 L_black >= L_mid 나오는 경우: percentile fallback, source='degenerate_fallback'.

    라벨 white를 L_mid 아래로 강제하여 monotonic 위배 유도.
    """
    preset_path = _write_preset(
        tmp_path,
        white=_basic_white_anchor(L=0.40),  # L_mid=0.5보다 낮음
        black=_basic_black_anchor(L=0.12),
    )
    bg_oklab = _make_bg_oklab()
    bg_an = _make_bg_an(L_black=0.05, L_mid=0.50, L_white=0.95)
    anchors = resolve_bg_anchors(bg_oklab, bg_an, preset_path=preset_path)

    # Sanity 위배 → percentile fallback
    assert anchors.L_black == 0.05
    assert anchors.L_white == 0.95
    assert anchors.white_source == "degenerate_fallback"
    assert anchors.black_source == "degenerate_fallback"


def test_bg_resolver_missing_preset_file():
    """preset_path가 존재하지 않는 파일: None으로 처리, fallback."""
    bg_oklab = _make_bg_oklab()
    bg_an = _make_bg_an()
    anchors = resolve_bg_anchors(
        bg_oklab, bg_an, preset_path=Path("/tmp/__nonexistent_preset__.json"),
    )
    assert anchors.white_source == "estimated"
    assert anchors.black_source == "estimated"


# ---------------------------------------------------------------------------
# FG resolver
# ---------------------------------------------------------------------------


def test_fg_resolver_uses_percentile():
    """FG percentile → FgAnchors 그대로 변환."""
    fg_an = _make_fg_an(L_black=0.10, L_mid=0.45, L_white=0.92)
    anchors = resolve_fg_anchors(fg_an)

    assert anchors.L_black == 0.10
    assert anchors.L_mid == 0.45
    assert anchors.L_white == 0.92


def test_fg_resolver_source_is_percentile():
    fg_an = _make_fg_an()
    anchors = resolve_fg_anchors(fg_an)
    assert anchors.source == "percentile"


def test_fg_resolver_passes_unused_args_silently():
    """preset_path/fg_image/alpha 제공해도 현재는 무시 (향후 확장 인자)."""
    fg_an = _make_fg_an()
    fake_image = np.zeros((10, 10, 3), dtype=np.float32)
    fake_alpha = np.ones((10, 10), dtype=np.float32)
    anchors = resolve_fg_anchors(
        fg_an,
        preset_path=Path("/tmp/__nonexistent_fg__.json"),
        fg_image=fake_image,
        alpha=fake_alpha,
    )
    # 무시되므로 percentile 결과와 동일
    assert anchors.source == "percentile"
    assert anchors.L_mid == fg_an.L_mid


# ---------------------------------------------------------------------------
# Preset loader (schema validation)
# ---------------------------------------------------------------------------


def test_load_preset_full_payload(tmp_path):
    """완전한 payload 파싱 성공."""
    preset_path = _write_preset(
        tmp_path,
        white=_basic_white_anchor(),
        black=_basic_black_anchor(),
    )
    preset = load_bg_preset(preset_path)
    assert preset is not None
    assert preset.schema_version == SCHEMA_VERSION
    assert preset.anchors.white is not None
    assert preset.anchors.black is not None
    assert preset.anchors.white.patches[0].type == "circle"
    assert preset.anchors.black.patches[0].type == "box"


def test_load_preset_missing_file_returns_none():
    assert load_bg_preset(Path("/tmp/__nonexistent__.json")) is None


def test_load_preset_rejects_unsupported_schema(tmp_path):
    preset_path = _write_preset(
        tmp_path,
        white=_basic_white_anchor(),
        schema_version="0.1.0",
    )
    with pytest.raises(BgPresetLoadError, match="schema_version"):
        load_bg_preset(preset_path)


def test_load_preset_rejects_invalid_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(BgPresetLoadError, match="invalid JSON"):
        load_bg_preset(p)


def test_load_preset_rejects_missing_required_field(tmp_path):
    p = tmp_path / "missing.json"
    p.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "bg_id": "x"}), encoding="utf-8")
    with pytest.raises(BgPresetLoadError, match="missing required"):
        load_bg_preset(p)


def test_load_preset_rejects_bad_patch_type(tmp_path):
    bad_white = {
        "patches": [{"type": "polygon", "x": 0, "y": 0}],
        "L": 0.8, "C": 0.0, "a": 0.0, "b": 0.0,
        "L_std_across_patches": 0.0,
    }
    preset_path = _write_preset(tmp_path, white=bad_white)
    with pytest.raises(BgPresetLoadError, match="circle"):
        load_bg_preset(preset_path)


def test_load_preset_circle_requires_r(tmp_path):
    bad_white = {
        "patches": [{"type": "circle", "x": 0, "y": 0}],  # r 누락
        "L": 0.8, "C": 0.0, "a": 0.0, "b": 0.0,
        "L_std_across_patches": 0.0,
    }
    preset_path = _write_preset(tmp_path, white=bad_white)
    with pytest.raises(BgPresetLoadError, match="r missing"):
        load_bg_preset(preset_path)


def test_load_preset_box_requires_w_h(tmp_path):
    bad_white = {
        "patches": [{"type": "box", "x": 0, "y": 0, "w": 10}],  # h 누락
        "L": 0.8, "C": 0.0, "a": 0.0, "b": 0.0,
        "L_std_across_patches": 0.0,
    }
    preset_path = _write_preset(tmp_path, white=bad_white)
    with pytest.raises(BgPresetLoadError, match="w/h missing"):
        load_bg_preset(preset_path)


def test_load_preset_labeled_at_optional(tmp_path):
    """labeled_at 누락 허용 (legacy 라벨용)."""
    preset_path = _write_preset(
        tmp_path,
        white=_basic_white_anchor(),
        black=_basic_black_anchor(),  # labeled_at 누락된 entry
    )
    preset = load_bg_preset(preset_path)
    assert preset is not None
    assert preset.anchors.black.labeled_at is None
