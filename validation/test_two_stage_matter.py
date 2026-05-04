"""Static and integration tests for matting v2.0 (TwoStageMatter)."""

from __future__ import annotations

import numpy as np
import pytest


# ── Static tests (no model weights required) ──────────────────────────────────


def test_imports():
    """v2.0: 모든 클래스 import 가능."""
    from compositing_proto.matting import (  # noqa: F401
        BiRefNetMatter,
        TwoStageConfig,
        TwoStageMatter,
        ViTMatteRefiner,
        generate_trimap,
        trimap_statistics,
    )


def test_config_defaults():
    """v2.0: TwoStageConfig default 값 검증."""
    from compositing_proto.matting import TwoStageConfig

    cfg = TwoStageConfig()
    assert cfg.birefnet_resolution == 1024
    assert cfg.vitmatte_resolution == 1024
    assert cfg.erode_inner == 20
    assert cfg.erode_outer == 40
    assert cfg.alpha_gamma == 1.5
    assert cfg.birefnet_model_id == "ZhengPeng7/BiRefNet_HR-matting"
    assert cfg.vitmatte_model_id == "hustvl/vitmatte-small-composition-1k"


def test_trimap_generation_shape_dtype():
    """generate_trimap 출력 shape, dtype 검증."""
    from compositing_proto.matting import generate_trimap

    alpha = np.random.rand(512, 384).astype(np.float32)
    trimap = generate_trimap(alpha, erode_inner=8, erode_outer=16)
    assert trimap.shape == (512, 384)
    assert trimap.dtype == np.uint8
    unique = np.unique(trimap)
    assert set(unique.tolist()).issubset({0, 128, 255})


def test_trimap_statistics_keys():
    """trimap_statistics 결과 dict 형식."""
    from compositing_proto.matting import generate_trimap, trimap_statistics

    alpha = np.random.rand(256, 256).astype(np.float32)
    trimap = generate_trimap(alpha)
    stats = trimap_statistics(trimap)
    assert set(stats.keys()) == {
        "fg_pixels",
        "bg_pixels",
        "unknown_pixels",
        "fg_ratio",
        "bg_ratio",
        "unknown_ratio",
    }
    assert abs(stats["fg_ratio"] + stats["bg_ratio"] + stats["unknown_ratio"] - 1.0) < 1e-6


def test_two_stage_matter_repr():
    """TwoStageMatter repr 출력 형식 (실제 모델 로드 안 함)."""
    from compositing_proto.matting import TwoStageMatter

    m = TwoStageMatter(device="cpu")  # init은 lazy — 모델 미로드
    s = repr(m)
    assert "TwoStageMatter" in s
    assert "1024" in s
    assert "1.5" in s


# ── Integration smoke tests (model weights required) ──────────────────────────


@pytest.mark.requires_model
def test_two_stage_extract_returns_valid_alpha():
    """TwoStageMatter.extract 정상 동작 (실제 모델 호출)."""
    from compositing_proto.matting import TwoStageMatter

    matter = TwoStageMatter(device="cpu")
    img = np.random.randint(0, 255, (512, 384, 3), dtype=np.uint8)
    alpha = matter.extract(img)
    assert alpha.shape == (512, 384)
    assert alpha.dtype == np.float32
    assert 0.0 <= alpha.min() <= alpha.max() <= 1.0
    matter.release()


@pytest.mark.requires_model
def test_two_stage_return_intermediates():
    """return_intermediates=True dict 반환 검증."""
    from compositing_proto.matting import TwoStageMatter

    matter = TwoStageMatter(device="cpu")
    img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    result = matter.extract(img, return_intermediates=True)
    assert set(result.keys()) == {
        "alpha",
        "coarse_alpha",
        "trimap",
        "trimap_stats",
        "timings",
    }
    assert result["alpha"].shape == (256, 256)
    assert result["coarse_alpha"].shape == (256, 256)
    assert result["trimap"].shape == (256, 256)
    matter.release()
