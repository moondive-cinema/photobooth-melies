"""birefnet_matting v1.1 정적 검증 (네트워크/GPU 무관).

- MODEL_ID_DEFAULT, resolution default
- extract() 시그니처에 refine 제거
- _refine_alpha 모듈에서 완전 제거
- CLI --no-refine 옵션 제거
"""

import inspect

import numpy as np
import pytest

from compositing_proto.matting import birefnet_matting
from compositing_proto.matting.birefnet_matting import BiRefNetMatter


def test_default_model_id_is_hr_matting():
    """v1.1: default 체크포인트 변경 보장."""
    assert BiRefNetMatter.MODEL_ID_DEFAULT == "ZhengPeng7/BiRefNet_HR-matting"


def test_default_resolution_is_1024():
    """v1.1: M1 환경 제약으로 default resolution 1024."""
    sig = inspect.signature(BiRefNetMatter.__init__)
    assert sig.parameters["resolution"].default == 1024


def test_extract_signature_no_refine_param():
    """v1.1: refine 파라미터 제거 보장."""
    sig = inspect.signature(BiRefNetMatter.extract)
    assert "refine" not in sig.parameters


def test_refine_alpha_removed_from_module():
    """v1.1: _refine_alpha 함수가 모듈에서 완전 제거됨."""
    assert not hasattr(birefnet_matting, "_refine_alpha")


def test_cli_no_refine_option_removed():
    """v1.1: CLI --no-refine 옵션 제거."""
    src = inspect.getsource(birefnet_matting.main)
    assert "--no-refine" not in src
    assert "no_refine" not in src


@pytest.mark.requires_model
def test_extract_returns_valid_alpha():
    """기본 extract가 올바른 shape/dtype/range 반환."""
    matter = BiRefNetMatter(device="cpu", resolution=1024)
    img = np.random.randint(0, 255, (512, 384, 3), dtype=np.uint8)
    alpha = matter.extract(img)
    assert alpha.shape == (512, 384)
    assert alpha.dtype == np.float32
    assert 0.0 <= alpha.min() <= alpha.max() <= 1.0
