"""validation/test_compositor.py — Phase 7 Step 3.

§6.1.4의 10+ 테스트.
"""

from __future__ import annotations

import numpy as np
import pytest

from compositing_proto.core import (
    CompositePreset,
    CompositingInput,
    CompositingOutput,
    CompositingPipeline,
    DebugConfig,
)
from compositing_proto.core.layout import LayoutPreset


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_input(h: int = 64, w: int = 64) -> CompositingInput:
    rng = np.random.default_rng(42)
    fg = rng.random((h, w, 3), dtype=np.float32)
    bg = rng.random((h, w, 3), dtype=np.float32)
    # alpha: 둥근 마스크 (인물 흉내)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2, w / 2
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    radius = min(h, w) * 0.4
    alpha = np.clip(1.0 - (rr - radius) / 5.0, 0.0, 1.0).astype(np.float32)
    return CompositingInput(fg=fg, bg=bg, alpha=alpha)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_default_preset_runs():
    """CompositePreset() 기본값으로 run() 정상 동작."""
    pipeline = CompositingPipeline(CompositePreset())
    output = pipeline.run(_make_input())
    assert isinstance(output, CompositingOutput)


def test_output_shapes():
    """output.rgb.shape == (canvas_h, canvas_w, 3), alpha.shape == (h, w)."""
    inp = _make_input(h=80, w=120)
    output = CompositingPipeline(CompositePreset()).run(inp)
    assert output.rgb.shape == (80, 120, 3)
    assert output.alpha.shape == (80, 120)


def test_output_dtype():
    """출력 dtype float32, 값 범위 [0, 1]."""
    output = CompositingPipeline(CompositePreset()).run(_make_input())
    assert output.rgb.dtype == np.float32
    assert output.rgb.min() >= 0.0
    assert output.rgb.max() <= 1.0


def test_grain_plates_keys():
    """output.grain_plates keys == {'bg', 'fg'}."""
    output = CompositingPipeline(CompositePreset()).run(_make_input())
    assert set(output.grain_plates.keys()) == {"bg", "fg"}


def test_grain_plates_default_zeros():
    """placeholder degrain → residual all zeros."""
    output = CompositingPipeline(CompositePreset()).run(_make_input())
    for plate in output.grain_plates.values():
        np.testing.assert_array_equal(plate.residual, np.zeros_like(plate.residual))


def test_grain_plates_source_labels():
    """plate.source 라벨 확인."""
    output = CompositingPipeline(CompositePreset()).run(_make_input())
    assert output.grain_plates["bg"].source == "bg_extracted"
    assert output.grain_plates["fg"].source == "fg_extracted"


def test_intermediates_disabled():
    """DebugConfig(enabled=False) → output.intermediates is None."""
    output = CompositingPipeline(CompositePreset()).run(_make_input())
    assert output.intermediates is None


def test_intermediates_enabled():
    """DebugConfig(enabled=True) → 5+ stage snapshot."""
    debug = DebugConfig(enabled=True, intermediate_resolution=(64, 64))
    pipeline = CompositingPipeline(CompositePreset(), debug=debug)
    output = pipeline.run(_make_input())
    assert output.intermediates is not None
    keys = set(output.intermediates.keys())
    expected = {
        "00_input_fg",
        "00_input_bg",
        "01_clean_fg",
        "01_clean_bg",
        "02_stage1_fg",
        "03_stage2_fg",
        "03_stage2_bg",
        "04_composite_linear",
        "05_output",
    }
    # 최소 5개 이상 채워져 있어야 함
    assert len(keys) >= 5
    # 그리고 핵심 키가 모두 들어있어야 함
    assert expected.issubset(keys)


def test_input_analysis_cache():
    """input.fg_analysis/bg_analysis 사전 제공 시 재계산하지 않고 그대로 사용.

    캐시된 analysis와 None일 때 결과가 같음을 확인 (간접 검증).
    """
    inp = _make_input()
    pipeline = CompositingPipeline(CompositePreset())

    # 1차: analysis 캐시 없이 실행
    out1 = pipeline.run(inp)

    # 2차: analysis 직접 주입 (재계산 회피 path)
    from compositing_proto.core.color_analysis import analyze_bg, analyze_fg

    inp2 = CompositingInput(
        fg=inp.fg,
        bg=inp.bg,
        alpha=inp.alpha,
        fg_analysis=analyze_fg(inp.fg, inp.alpha),
        bg_analysis=analyze_bg(inp.bg),
    )
    out2 = pipeline.run(inp2)
    np.testing.assert_allclose(out1.rgb, out2.rgb, atol=1e-6)


def test_overlay_application():
    """overlay_enabled=True + overlay 입력 → composite 결과에 overlay 흔적."""
    inp = _make_input()
    h, w = inp.fg.shape[:2]
    overlay = np.full((h, w, 3), 0.9, dtype=np.float32)
    overlay_alpha = np.zeros((h, w), dtype=np.float32)
    overlay_alpha[5:15, 5:15] = 1.0  # 좌상단 작은 패치
    inp_with_overlay = CompositingInput(
        fg=inp.fg, bg=inp.bg, alpha=inp.alpha,
        overlay=overlay, overlay_alpha=overlay_alpha,
    )

    preset_off = CompositePreset()
    preset_on = CompositePreset(layout=LayoutPreset(overlay_enabled=True))

    out_off = CompositingPipeline(preset_off).run(inp_with_overlay)
    out_on = CompositingPipeline(preset_on).run(inp_with_overlay)

    # overlay 영역에서 결과가 달라야 함
    diff = np.abs(out_on.rgb[5:15, 5:15] - out_off.rgb[5:15, 5:15]).max()
    assert diff > 0.05


def test_resolution_independence():
    """같은 정규화 layout이 다른 해상도에서 비례적으로 동일한 시각 결과."""
    rng = np.random.default_rng(123)
    fg_lo = rng.random((128, 128, 3), dtype=np.float32)
    bg_lo = rng.random((128, 128, 3), dtype=np.float32)
    alpha_lo = np.ones((128, 128), dtype=np.float32)
    # 2× upsample (단순 nearest, 시각적으로 비슷한 콘텐츠)
    fg_hi = np.repeat(np.repeat(fg_lo, 2, axis=0), 2, axis=1)
    bg_hi = np.repeat(np.repeat(bg_lo, 2, axis=0), 2, axis=1)
    alpha_hi = np.ones((256, 256), dtype=np.float32)

    preset = CompositePreset(
        layout=LayoutPreset(fg_translate_norm=(0.1, 0.0))
    )

    out_lo = CompositingPipeline(preset).run(
        CompositingInput(fg=fg_lo, bg=bg_lo, alpha=alpha_lo)
    )
    out_hi = CompositingPipeline(preset).run(
        CompositingInput(fg=fg_hi, bg=bg_hi, alpha=alpha_hi)
    )
    # 평균 RGB가 비슷해야 (border 영역 비율 동일)
    mean_lo = float(out_lo.rgb.mean())
    mean_hi = float(out_hi.rgb.mean())
    assert abs(mean_lo - mean_hi) < 0.02


def test_qc_module_removed():
    """from compositing_proto.core import qc → ImportError (qc.py 삭제 검증)."""
    with pytest.raises(ImportError):
        from compositing_proto.core import qc  # noqa: F401


def test_alpha_range():
    """출력 alpha가 [0, 1] 범위."""
    output = CompositingPipeline(CompositePreset()).run(_make_input())
    assert output.alpha.dtype == np.float32
    assert output.alpha.min() >= 0.0
    assert output.alpha.max() <= 1.0
