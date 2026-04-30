# Phase 1.5 작업 명세서 — color_analysis.py 확장

**대상 파일**: `src/compositing_proto/core/color_analysis.py`
**작성일**: 2026-04-30
**전체 commits**: 5개
**예상 소요**: 4-6시간
**완료 후**: Phase 2 진입 (tone_match + cast_match + skin_restore 신설)

---

## 목차

- [0. 사전 점검](#0-사전-점검)
- [Commit 1: Confidence Weight Bug Fix](#commit-1-confidence-weight-bug-fix)
- [Commit 2: Ambient/Direct Sub-cast 분리](#commit-2-ambientdirect-sub-cast-분리)
- [Commit 3: RGB Zone Cast 측정](#commit-3-rgb-zone-cast-측정)
- [Commit 4: Inspect 도구 업데이트](#commit-4-inspect-도구-업데이트)
- [Commit 5: phase1_summary.md 갱신](#commit-5-phase1_summarymd-갱신)
- [종합 합격 기준](#종합-합격-기준)
- [위험 요소](#위험-요소)

---

## 0. 사전 점검

작업 시작 전:

- [ ] 현재 19개 테스트 통과 확인:
      ```bash
      pytest validation/test_color_analysis.py -v
      ```
- [ ] 8 BG 카탈로그 분석 결과 baseline 기록 (cast, confidence, 5-point anchor 현재 값 — Commit 5에서 비교용)
- [ ] `colorspace.py`의 `luminance_zone_weights` 함수 시그니처 확인:
      ```python
      shadow_w, midtone_w, highlight_w = luminance_zone_weights(L)
      ```
      (Commit 3에서 사용)
- [ ] `_estimate_wb_cast` 호출처 grep — `analyze_bg` 외에 없는지 확인:
      ```bash
      grep -rn "_estimate_wb_cast" src/ tools/ validation/
      ```
- [ ] 작업 branch 생성:
      ```bash
      git checkout -b phase-1-5-bg-analyzer
      ```

---

## Commit 1: Confidence Weight Bug Fix

**성격**: behavior change (bug fix)
**소요**: 30분
**의존성**: 없음

### 변경 내용

#### `_cue_agreement` 함수 본체 교체 (line ~285-313)

**Before**:
```python
def _cue_agreement(cues: list[tuple[float, float, float]]) -> float:
    """활성화된 cue 간 (a, b) 평균 거리를 confidence로 변환.

    cues: [(a, b, weight), ...]. weight=0인 cue는 제외.
    """
    active = [(a, b) for a, b, w in cues if w > 0]

    if len(active) <= 1:
        # 활성 cue 1개 이하 — 일치도 측정 불가, 중간 confidence
        return 0.5

    # 모든 쌍의 거리 평균
    total_dist = 0.0
    pairs = 0
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            da = active[i][0] - active[j][0]
            db = active[i][1] - active[j][1]
            total_dist += (da * da + db * db) ** 0.5
            pairs += 1

    avg_dist = total_dist / pairs
    # 거리 0이면 confidence 1, _CAST_AGREEMENT_REF 이상이면 0
    confidence = max(0.0, 1.0 - avg_dist / _CAST_AGREEMENT_REF)
    return float(confidence)
```

**After**:
```python
def _cue_agreement(cues: list[tuple[float, float, float]]) -> float:
    """활성화된 cue 간 weight-aware (a, b) 거리 평균을 confidence로 변환.

    cues: [(a, b, weight), ...].

    Weight-aware (260430 bug fix): 약한 cue (weight 작음)가 강한 cue들의
    일치를 깎지 않도록 weight product로 가중. 가중평균은 weight 반영하면서
    confidence는 무시하던 비대칭을 해소.

    예시 — Dining room:
    - gw + dom: (a, b) 거리 0.006 (강하게 일치, 둘 다 high weight)
    - bn: weight 0.046 (사실상 비활성, 다른 방향)
    - 수정 전: 단순 평균 → conf 0.0 (bn이 일치를 깎음)
    - 수정 후: weight product 가중 → conf 0.85+ (bn 자동 감쇠)

    Edge cases:
    - cue 1개 이하: disagreement 정의 불가 → 0.5 fallback (보수적)
    - 모든 weight 사실상 0 (단색 BG without cast): 0.0 fallback
    """
    if len(cues) <= 1:
        return 0.5

    weighted_dist = 0.0
    total_w = 0.0
    for i in range(len(cues)):
        for j in range(i + 1, len(cues)):
            ai, bi, wi = cues[i]
            aj, bj, wj = cues[j]
            w = wi * wj
            da = ai - aj
            db = bi - bj
            d = (da * da + db * db) ** 0.5
            weighted_dist += d * w
            total_w += w

    if total_w < 1e-6:
        return 0.0  # 모든 cue 사실상 죽음 → 신호 없음

    avg_dist = weighted_dist / total_w
    confidence = max(0.0, 1.0 - avg_dist / _CAST_AGREEMENT_REF)
    return float(confidence)
```

### 주요 변경점

1. **`active` filter 제거** — 모든 cue가 거리 계산에 참여, weight product가 자동 감쇠
2. **Weight product (`wi * wj`)** 를 거리 평균의 가중치로 사용
3. **모든 cue weight 0** 인 경우 0.0 fallback 추가 (이전엔 division by zero 위험)
4. **`len(cues) <= 1`** 가드만 유지 (실제론 거의 발생 안 함, 정상 호출은 항상 3개)

### 테스트 추가

`validation/test_color_analysis.py`에 다음 5개 추가. import에 `_cue_agreement` 포함되어 있는지 확인:

```python
def test_confidence_dining_room_case():
    """gw + dom 강하게 일치, bright cue 거의 죽음 → high conf.

    Bug 수정 회귀 방지의 핵심 케이스.
    """
    cues = [
        (+0.023, +0.064, 0.5),   # gray-world (fixed weight)
        (+0.025, +0.066, 1.0),   # dominant (strong)
        (-0.05,  +0.10,  0.05),  # bright (almost dead, different direction)
    ]
    conf = _cue_agreement(cues)
    assert conf > 0.85, f"Expected high conf, got {conf:.3f}"


def test_confidence_truly_mixed_lighting():
    """모든 cue 살아있지만 방향 다름 → low conf 유지."""
    cues = [
        (+0.025, +0.067, 0.5),
        (+0.001, +0.020, 1.0),
        (+0.060, +0.090, 1.0),
    ]
    conf = _cue_agreement(cues)
    assert conf < 0.4, f"Expected low conf (mixed), got {conf:.3f}"


def test_confidence_all_cues_dead():
    """모든 cue weight 사실상 0 → 0.0 fallback."""
    cues = [
        (0.0, 0.0, 0.001),
        (0.0, 0.0, 0.001),
    ]
    assert _cue_agreement(cues) == 0.0


def test_confidence_single_cue():
    """Cue 1개 → 0.5 fallback (disagreement 정의 불가)."""
    cues = [(0.01, 0.02, 0.5)]
    assert _cue_agreement(cues) == 0.5


def test_confidence_alpine_lake_unchanged():
    """모든 cue 일치 (Alpine처럼 균일 D65) → high conf 유지 (회귀)."""
    cues = [
        (-0.006, -0.012, 0.5),
        (-0.005, -0.011, 1.0),
        (-0.007, -0.013, 1.0),
    ]
    conf = _cue_agreement(cues)
    assert conf > 0.9, f"Expected high conf (uniform D65), got {conf:.3f}"
```

### 합격 기준

#### 단위 테스트
```bash
pytest validation/test_color_analysis.py -v
```
**기존 19 + 신규 5 = 24개 모두 pass**

#### 8 BG 카탈로그 confidence 재측정
```bash
python -m tools.inspect_color_analysis <bg_path> --cues
```

| BG | 수정 전 | 수정 후 기대 | 검증 의미 |
|---|---|---|---|
| Alpine lake     | 0.94 | 0.94 ± 0.02 | 회귀 방지 |
| **Dining room** | **0.00** | **0.85+** | **수정 핵심 검증** |
| Sunset beach    | 0.00 | < 0.4 | over-correction 방지 |
| Brick gallery   | 0.27 | 0.30 ± 0.10 | mild change 허용 |
| Garden arch     | 0.41 | 0.41 ± 0.10 | mild change 허용 |
| Golden landscape| 0.00 | 0.10 ~ 0.30 | mild improvement |
| Xmas tree       | 0.00 | 0.10 ~ 0.30 | 진짜 mixed 유지 |
| Green wall      | 0.36 | 0.40 ± 0.10 | mild change |

핵심 합격 조건:
- ✅ Dining room **0.85+** 달성
- ✅ Alpine lake **0.9+ 유지**
- ✅ Sunset beach **0.5 미만** 유지

#### Commit message
```
fix(color_analysis): weight-aware cue agreement

_cue_agreement now weighs pairwise distances by cue weight product,
so nearly-dead cues (weight ~0.05) don't drag down agreement of
strong cues. Fixes dining_room confidence dropping to 0.0 despite
gw+dom being well-aligned.

Single-cue and all-cues-dead fallbacks: 0.5 and 0.0 respectively.

Validation: 8 BG catalog conf re-measured.
- Dining room: 0.0 → 0.9+ (bug fix verified)
- Alpine lake: 0.94 unchanged (regression prevented)
- Sunset beach: 0.0 → ~0.2 (mixed lighting still flagged)
```

---

## Commit 2: Ambient/Direct Sub-cast 분리

**성격**: additive (신규 측정 인프라)
**소요**: 1.5-2시간
**의존성**: Commit 1

### 변경 1: 신규 상수 추가

모듈 상단의 `_CAST_AGREEMENT_REF` 상수 다음에 추가 (line ~135 근처):

```python
# Direct cast 활성 임계 — bright_neutral cue weight가 이 값 이하면
# direct sub-cast unavailable (NaN). 0.1은 5% 면적의 흰 영역에 약한 cast 정도.
# 너무 낮으면 noise 잡음, 너무 높으면 mid-bright BG에서 direct 못 잡음.
_DIRECT_MIN_WEIGHT = 0.1

# Ambient confidence 정규화 — gw fixed 0.5 + dom max 1.0 = max 1.5
_MAX_AMBIENT_WEIGHT = 1.5
```

### 변경 2: 신규 함수 `_compute_sub_casts`

`_cue_agreement` 함수 다음에 추가:

```python
def _compute_sub_casts(
    gw: tuple[float, float, float],
    bn: tuple[float, float, float],
    dom: tuple[float, float, float],
) -> tuple[
    tuple[float, float, float],  # ambient (a, b, confidence)
    tuple[float, float, float],  # direct (a, b, confidence)
]:
    """4-cue를 ambient (gw + dom)와 direct (bn) 두 sub-cast로 분리.

    Ultimatte 12 Ambient/Direct Light 분리 통찰의 사전 측정.

    물리적 의미:
    - 흰 표면 cast (bright_neutral) = 환경광 직접 측정
      (white card / color checker 워크플로우와 같은 원리)
    - 장면 평균 + 색상 peak (gray_world + dominant) = 확산 환경광 평균
    - 두 값이 다르면 mixed lighting (sunset의 sky vs sun)

    cast_match는 단일 cast (cast_a, cast_b) 사용 유지. 본 sub-cast는
    측정만, 향후 v1.7+ split-toning 또는 zone-별 cast 도입 시 활용.

    Args:
        gw: gray_world cue (a, b, weight). weight는 fixed _GRAY_WORLD_WEIGHT.
        bn: bright_neutral cue (a, b, weight). weight 0~1.
        dom: dominant cue (a, b, weight). weight 0~1.

    Returns:
        (ambient, direct), each as (a, b, confidence).
        direct는 bn weight 미달 시 (NaN, NaN, weight) 형태.
    """
    gw_a, gw_b, gw_w = gw
    bn_a, bn_b, bn_w = bn
    dom_a, dom_b, dom_w = dom

    # Ambient = gw + dom 가중평균
    ambient_w_sum = gw_w + dom_w
    if ambient_w_sum > 1e-6:
        ambient_a = (gw_a * gw_w + dom_a * dom_w) / ambient_w_sum
        ambient_b = (gw_b * gw_w + dom_b * dom_w) / ambient_w_sum
    else:
        ambient_a = ambient_b = 0.0
    ambient_conf = float(np.clip(ambient_w_sum / _MAX_AMBIENT_WEIGHT, 0.0, 1.0))

    # Direct = bn 직접값. weight 미달 시 NaN.
    if bn_w >= _DIRECT_MIN_WEIGHT:
        direct_a, direct_b = float(bn_a), float(bn_b)
    else:
        direct_a = direct_b = float("nan")
    direct_conf = float(bn_w)

    return (ambient_a, ambient_b, ambient_conf), (direct_a, direct_b, direct_conf)
```

### 변경 3: `_estimate_wb_cast` 시그니처 확장

cue 산출을 한 번만 하고 sub-cast도 같은 데이터로 계산하기 위해.

**Before** (line ~190-220):
```python
def _estimate_wb_cast(
    L: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[float, float, float, float]:
    """Multi-cue WB 추정. ...

    Returns:
        (cast_a, cast_b, confidence, chroma_variance).
    """
    # Cue 1: Gray-world
    gw_a, gw_b, gw_w = _cue_gray_world(a, b)

    # Cue 2: Bright-neutral
    bn_a, bn_b, bn_w = _cue_bright_neutral(L, a, b)

    # Cue 3: Dominant chromaticity (Oklab a,b 평면 mode)
    dom_a, dom_b, dom_w, chroma_var = _cue_dominant(a, b)

    # 가중평균 결합
    total_w = gw_w + bn_w + dom_w
    cast_a = (gw_a * gw_w + bn_a * bn_w + dom_a * dom_w) / total_w
    cast_b = (gw_b * gw_w + bn_b * bn_w + dom_b * dom_w) / total_w

    # Confidence: 활성 cue 간 일치도
    confidence = _cue_agreement(
        [(gw_a, gw_b, gw_w), (bn_a, bn_b, bn_w), (dom_a, dom_b, dom_w)]
    )

    return float(cast_a), float(cast_b), confidence, chroma_var
```

**After**:
```python
def _estimate_wb_cast(
    L: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[
    float,                        # cast_a
    float,                        # cast_b
    float,                        # confidence
    float,                        # chroma_variance
    tuple[float, float, float],   # ambient (a, b, confidence)
    tuple[float, float, float],   # direct (a, b, confidence)
]:
    """Multi-cue WB 추정 + Phase 1.5 ambient/direct sub-cast 분리.

    Cheng 2015 features 기반: average / brightest / dominant chromaticity.
    (Cheng의 dominant + mode는 Oklab a,b 평면 dominant 1개로 통합 — Oklab은
    이미 luminance와 분리되어 있어 두 개 따로 둘 이유 없음.)

    Phase 1.5 (260430): cue 산출 직후 ambient/direct sub-cast도 계산.
    측정만 — 단일 cast (cast_a, cast_b)는 기존대로 가중평균.

    Returns:
        (cast_a, cast_b, confidence, chroma_variance, ambient, direct).
    """
    # Cue 1: Gray-world
    gw = _cue_gray_world(a, b)

    # Cue 2: Bright-neutral
    bn = _cue_bright_neutral(L, a, b)

    # Cue 3: Dominant chromaticity (Oklab a,b 평면 mode)
    dom_a, dom_b, dom_w, chroma_var = _cue_dominant(a, b)
    dom = (dom_a, dom_b, dom_w)

    gw_a, gw_b, gw_w = gw
    bn_a, bn_b, bn_w = bn

    # 가중평균 결합 (단일 cast)
    total_w = gw_w + bn_w + dom_w
    cast_a = (gw_a * gw_w + bn_a * bn_w + dom_a * dom_w) / total_w
    cast_b = (gw_b * gw_w + bn_b * bn_w + dom_b * dom_w) / total_w

    # Confidence: 활성 cue 간 일치도 (weight-aware, Commit 1 fix 적용)
    confidence = _cue_agreement([gw, bn, dom])

    # Phase 1.5: ambient/direct 분리
    ambient, direct = _compute_sub_casts(gw, bn, dom)

    return float(cast_a), float(cast_b), confidence, chroma_var, ambient, direct
```

### 변경 4: `BgColorAnalysis` 확장

기존 dataclass에 6 필드 추가 (line ~50 근처):

```python
@dataclass(frozen=True)
class BgColorAnalysis:
    """배경 측정 결과.

    cast_match.preset.a/b의 자동 입력, tone_match의 target anchor.
    """

    # ─── Phase 1: 기존 필드 ────────────────────────────────────────────────

    # Cast (Oklab a, b 단위. 시각적 의미: a=마젠타-그린, b=옐로우-블루)
    cast_a: float
    cast_b: float
    cast_confidence: float  # 0~1, 활성 cue 간 일치도

    # Tone anchor 5-point (Oklab L 단위)
    L_black: float
    L_shadow: float
    L_mid: float
    L_highlight: float
    L_white: float

    # Chroma 분산
    chroma_variance: float

    # ─── Phase 1.5 신규 (260430): 측정만, Phase 2 미사용 ───────────────────

    # Sub-cast (Ultimatte ambient/direct insight, Phase 2 cast_match 미사용)
    # 4-cue 합치기 전 두 sub-cast를 분리 노출. 향후 split-toning 활용.
    ambient_cast_a: float       # gray_world + dominant 가중평균
    ambient_cast_b: float
    ambient_confidence: float   # (gw.w + dom.w) / 1.5, clamped 0~1

    direct_cast_a: float        # bright_neutral cue 직접값
    direct_cast_b: float        # bright cue weight < _DIRECT_MIN_WEIGHT 시 NaN
    direct_confidence: float    # bright cue weight 자체
```

### 변경 5: `analyze_bg` 통합

**Before** (line ~150-175):
```python
def analyze_bg(bg_srgb: np.ndarray) -> BgColorAnalysis:
    """..."""
    bg_oklab = colorspace.srgb_to_oklab(bg_srgb)
    L = bg_oklab[..., 0]
    a = bg_oklab[..., 1]
    b = bg_oklab[..., 2]

    pcts = np.percentile(L, _TONE_PERCENTILES)
    cast_a, cast_b, cast_conf, chroma_var = _estimate_wb_cast(L, a, b)

    return BgColorAnalysis(
        cast_a=cast_a,
        cast_b=cast_b,
        cast_confidence=cast_conf,
        L_black=float(pcts[0]),
        L_shadow=float(pcts[1]),
        L_mid=float(pcts[2]),
        L_highlight=float(pcts[3]),
        L_white=float(pcts[4]),
        chroma_variance=chroma_var,
    )
```

**After**:
```python
def analyze_bg(bg_srgb: np.ndarray) -> BgColorAnalysis:
    """..."""
    bg_oklab = colorspace.srgb_to_oklab(bg_srgb)
    L = bg_oklab[..., 0]
    a = bg_oklab[..., 1]
    b = bg_oklab[..., 2]

    pcts = np.percentile(L, _TONE_PERCENTILES)
    cast_a, cast_b, cast_conf, chroma_var, ambient, direct = _estimate_wb_cast(L, a, b)
    ambient_a, ambient_b, ambient_conf = ambient
    direct_a, direct_b, direct_conf = direct

    return BgColorAnalysis(
        cast_a=cast_a,
        cast_b=cast_b,
        cast_confidence=cast_conf,
        L_black=float(pcts[0]),
        L_shadow=float(pcts[1]),
        L_mid=float(pcts[2]),
        L_highlight=float(pcts[3]),
        L_white=float(pcts[4]),
        chroma_variance=chroma_var,
        # Phase 1.5
        ambient_cast_a=ambient_a,
        ambient_cast_b=ambient_b,
        ambient_confidence=ambient_conf,
        direct_cast_a=direct_a,
        direct_cast_b=direct_b,
        direct_confidence=direct_conf,
    )
```

### 테스트 추가

```python
def test_ambient_direct_single_illuminant():
    """균일 D65 BG: ambient ≈ direct ≈ neutral cool. 두 sub-cast 가까움.

    helper: 기존 test 모듈의 합성 BG 유틸 재사용.
    없으면 Oklab → sRGB round-trip으로 합성.
    """
    srgb = _synth_uniform_cast_bg(a_target=-0.006, b_target=-0.012, size=512)
    bg = analyze_bg(srgb)

    # Ambient는 cool 방향
    assert bg.ambient_cast_b < 0

    # Direct가 활성이면: 거리 작아야 함 (single illuminant)
    if not np.isnan(bg.direct_cast_b):
        d = ((bg.ambient_cast_a - bg.direct_cast_a) ** 2
             + (bg.ambient_cast_b - bg.direct_cast_b) ** 2) ** 0.5
        assert d < 0.02, f"Sub-casts diverge for single illuminant: dist={d:.4f}"


def test_ambient_direct_dual_illuminant_diverges():
    """Sunset BG: ambient (sky/scene avg) vs direct (sun/highlight) 갈라짐.

    합성: warm magenta 영역 + 흰 highlight (sun) 일부.
    """
    srgb = _synth_sunset_bg(size=512)
    bg = analyze_bg(srgb)

    # Direct 활성 (highlight 영역 있음)
    assert not np.isnan(bg.direct_cast_b), "Sunset should have active direct cast"

    # 두 sub-cast 거리 명확히 큼
    d = ((bg.ambient_cast_a - bg.direct_cast_a) ** 2
         + (bg.ambient_cast_b - bg.direct_cast_b) ** 2) ** 0.5
    assert d > 0.02, f"Sub-casts should diverge for sunset: dist={d:.4f}"


def test_direct_unavailable_when_bright_cue_dead():
    """단조로운 colored BG: direct cast NaN."""
    srgb = _synth_uniform_cast_bg(a_target=+0.06, b_target=+0.02, size=512)
    bg = analyze_bg(srgb)

    assert np.isnan(bg.direct_cast_a)
    assert np.isnan(bg.direct_cast_b)
    assert bg.direct_confidence < _DIRECT_MIN_WEIGHT

    # Ambient는 정상
    assert not np.isnan(bg.ambient_cast_a)
    assert bg.ambient_confidence > 0.3


def test_phase1_5_single_cast_unchanged():
    """Phase 1.5 추가가 기존 단일 cast 변경 없음 (회귀)."""
    srgb = _synth_uniform_cast_bg(a_target=-0.006, b_target=-0.012, size=512)
    bg = analyze_bg(srgb)

    assert abs(bg.cast_a - (-0.006)) < 0.005
    assert abs(bg.cast_b - (-0.012)) < 0.005
    # Commit 1 fix로 균일 BG는 high conf
    assert bg.cast_confidence > 0.85
```

**helper 함수 spec** (없으면 신설):
- `_synth_uniform_cast_bg(a_target, b_target, size)`: Oklab L=0.5 + 균일 (a, b) shift → sRGB round-trip
- `_synth_sunset_bg(size)`: 하단 2/3 warm magenta + 상단 1/3 일부 흰 highlight area (bright_neutral cue 활성화 가능 비율)

### 합격 기준

#### 단위 테스트
**기존 24 + 신규 4 = 28개 모두 pass**

#### Sub-cast 직관 검증 (8 BG 카탈로그)
- Alpine lake: ambient ≈ direct (둘 다 약한 cool, 거리 < 0.02)
- Sunset beach: ambient vs direct 거리 > 0.02 (mixed)
- Dining room: direct = NaN (no bright neutral)
- Xmas tree: direct = NaN 또는 활성이지만 ambient와 의미 있는 차이

#### 회귀
- 기존 cast_a, cast_b, cast_confidence 값 모두 Commit 1 결과와 **bit-exact 동일**
  (sub-cast 추가가 단일 cast 산출에 영향 없음)
- 5-point anchor 값 모두 동일

#### Commit message
```
feat(color_analysis): expose ambient/direct sub-casts

Adds 6 new fields to BgColorAnalysis representing the gw+dom (ambient)
and bn (direct) sub-casts before they're combined into single cast.
This is measurement-only infrastructure for future split-toning support
(v1.7+); current cast_match continues to use the single cast.

Maps to Ultimatte 12's Ambient/Direct Light separation: ambient is
diffuse environment light (gray world + color peak), direct is light
from white surfaces (which receive direct illuminant).

Direct is NaN when bright_neutral cue weight < _DIRECT_MIN_WEIGHT (0.1),
indicating no white-surface reference exists in the BG.
```

---

## Commit 3: RGB Zone Cast 측정

**성격**: additive (diagnostic — Nuke split-toning reference)
**소요**: 1시간
**의존성**: Commit 2 (BgColorAnalysis 확장 후)

### 변경 1: import 추가

모듈 상단 colorspace import에 `luminance_zone_weights` 추가. **확인 필요**: 이미 colorspace.py에 export되어 있는지.

```python
from . import colorspace
from .colorspace import luminance_zone_weights
```

또는 namespace 통일 위해:
```python
from . import colorspace

# ... 안에서 colorspace.luminance_zone_weights() 호출
```

기존 코드 컨벤션에 맞춰 선택.

### 변경 2: 신규 함수 `_compute_rgb_zone_casts`

`_compute_sub_casts` 다음에 추가:

```python
def _compute_rgb_zone_casts(
    bg_srgb: np.ndarray,
    L: np.ndarray,
) -> tuple[
    tuple[float, float, float],  # shadow (r, g, b)
    tuple[float, float, float],  # midtone
    tuple[float, float, float],  # highlight
]:
    """L 채널 zone weight로 sRGB R/G/B 평균 측정.

    Zone 정의는 cast_match와 동일 (luminance_zone_weights 함수 재사용).
    합산 weight는 BG 전체에서 1.0이 안 될 수 있음 (zone 사이 경계는 soft).

    출력 9 값. Diagnostic 용도 — Nuke split-toning workflow와 직접 비교
    reference. 향후 v1.7+ split-toning cast 도입 시 직접 활용 가능.

    Note: BG는 전체 영역 측정 (alpha 무관). FG와 달리 매팅 잔여 문제 없음.

    Args:
        bg_srgb: H×W×3 sRGB float [0,1].
        L: H×W Oklab L 채널. analyze_bg에서 이미 계산됨, 재사용.

    Returns:
        (shadow_rgb, midtone_rgb, highlight_rgb), each (r, g, b) tuple.
    """
    shadow_w, midtone_w, highlight_w = colorspace.luminance_zone_weights(L)

    def _weighted_mean_rgb(weights: np.ndarray) -> tuple[float, float, float]:
        w_sum = float(weights.sum())
        if w_sum < 1e-6:
            return (0.0, 0.0, 0.0)
        r = float((bg_srgb[..., 0] * weights).sum() / w_sum)
        g = float((bg_srgb[..., 1] * weights).sum() / w_sum)
        b = float((bg_srgb[..., 2] * weights).sum() / w_sum)
        return (r, g, b)

    return (
        _weighted_mean_rgb(shadow_w),
        _weighted_mean_rgb(midtone_w),
        _weighted_mean_rgb(highlight_w),
    )
```

### 변경 3: `BgColorAnalysis`에 9 필드 추가

Phase 1.5 섹션의 sub-cast 다음에 이어서:

```python
    # RGB zone cast (sRGB 0~1, diagnostic — Nuke split-toning reference)
    # zone weight는 Oklab L 기반 (cast_match와 동일).
    shadow_r: float
    shadow_g: float
    shadow_b: float
    midtone_r: float
    midtone_g: float
    midtone_b: float
    highlight_r: float
    highlight_g: float
    highlight_b: float
```

### 변경 4: `analyze_bg` 마지막 통합

```python
def analyze_bg(bg_srgb: np.ndarray) -> BgColorAnalysis:
    """..."""
    bg_oklab = colorspace.srgb_to_oklab(bg_srgb)
    L = bg_oklab[..., 0]
    a = bg_oklab[..., 1]
    b = bg_oklab[..., 2]

    pcts = np.percentile(L, _TONE_PERCENTILES)
    cast_a, cast_b, cast_conf, chroma_var, ambient, direct = _estimate_wb_cast(L, a, b)
    ambient_a, ambient_b, ambient_conf = ambient
    direct_a, direct_b, direct_conf = direct

    # Phase 1.5: RGB zone cast (split-toning diagnostic)
    shadow_rgb, midtone_rgb, highlight_rgb = _compute_rgb_zone_casts(bg_srgb, L)

    return BgColorAnalysis(
        cast_a=cast_a,
        cast_b=cast_b,
        cast_confidence=cast_conf,
        L_black=float(pcts[0]),
        L_shadow=float(pcts[1]),
        L_mid=float(pcts[2]),
        L_highlight=float(pcts[3]),
        L_white=float(pcts[4]),
        chroma_variance=chroma_var,
        # ambient/direct sub-cast
        ambient_cast_a=ambient_a,
        ambient_cast_b=ambient_b,
        ambient_confidence=ambient_conf,
        direct_cast_a=direct_a,
        direct_cast_b=direct_b,
        direct_confidence=direct_conf,
        # RGB zone cast
        shadow_r=shadow_rgb[0],
        shadow_g=shadow_rgb[1],
        shadow_b=shadow_rgb[2],
        midtone_r=midtone_rgb[0],
        midtone_g=midtone_rgb[1],
        midtone_b=midtone_rgb[2],
        highlight_r=highlight_rgb[0],
        highlight_g=highlight_rgb[1],
        highlight_b=highlight_rgb[2],
    )
```

### 테스트 추가

```python
def test_rgb_zone_uniform_bg():
    """균일 회색 BG: 모든 zone RGB가 거의 같아야 함."""
    srgb = np.full((256, 256, 3), 0.5, dtype=np.float32)
    bg = analyze_bg(srgb)

    zones = [
        ("shadow",    bg.shadow_r,    bg.shadow_g,    bg.shadow_b),
        ("midtone",   bg.midtone_r,   bg.midtone_g,   bg.midtone_b),
        ("highlight", bg.highlight_r, bg.highlight_g, bg.highlight_b),
    ]
    for name, r, g, b_val in zones:
        for c_name, c in zip("RGB", (r, g, b_val)):
            assert abs(c - 0.5) < 0.01, f"{name}.{c_name} drift: {c:.4f}"


def test_rgb_zone_split_toned_bg():
    """Split-toned BG: shadow=cool, highlight=warm. Zone에 반영."""
    srgb = _synth_split_toned_bg(
        shadow_rgb=(0.10, 0.12, 0.20),     # cool blue
        midtone_rgb=(0.50, 0.50, 0.50),    # neutral
        highlight_rgb=(0.90, 0.80, 0.60),  # warm orange
        size=512,
    )
    bg = analyze_bg(srgb)

    # Shadow는 B > R (cool)
    assert bg.shadow_b > bg.shadow_r
    # Highlight는 R > B (warm)
    assert bg.highlight_r > bg.highlight_b
    # Midtone은 거의 중성
    assert abs(bg.midtone_r - bg.midtone_b) < 0.05


def test_rgb_zone_does_not_break_oklab_pipeline():
    """RGB zone 추가가 Oklab 기반 cast/anchor 측정에 영향 없음 (회귀)."""
    rng = np.random.RandomState(42)
    srgb = rng.rand(256, 256, 3).astype(np.float32)
    bg = analyze_bg(srgb)

    # 기존 필드들이 정상 범위
    assert -0.4 < bg.cast_a < 0.4
    assert -0.4 < bg.cast_b < 0.4
    assert 0.0 <= bg.cast_confidence <= 1.0
    # 5-point monotonic
    assert (bg.L_black <= bg.L_shadow <= bg.L_mid
            <= bg.L_highlight <= bg.L_white)
    # 신규 RGB zone도 정상 범위
    assert 0.0 <= bg.shadow_r <= 1.0
    assert 0.0 <= bg.highlight_b <= 1.0
```

**helper `_synth_split_toned_bg` spec** (없으면 신설):
- 좌측 1/3: shadow_rgb 균일 영역
- 중앙 1/3: midtone_rgb
- 우측 1/3: highlight_rgb
- 또는 luminance gradient + zone별 다른 cast

### 합격 기준

#### 단위 테스트
**기존 28 + 신규 3 = 31개 모두 pass**

#### 회귀
- cast_a, cast_b, cast_confidence, 5-point anchor 모두 Commit 2 결과와 bit-exact 동일

#### 8 BG RGB zone 측정값
모든 BG 합리적 출력 (예: 0~1 범위, NaN 없음). Commit 5에서 표로 정리.

#### Commit message
```
feat(color_analysis): RGB zone cast measurements

Adds 9 fields to BgColorAnalysis: weighted-mean R/G/B for shadow,
midtone, and highlight zones (zone weights from luminance_zone_weights,
same as cast_match).

Diagnostic only — Nuke split-toning workflow reference. Future v1.7+
split-toning cast_match can consume these directly without algorithmic
change to BG analysis.
```

---

## Commit 4: Inspect 도구 업데이트

**대상**: `tools/inspect_color_analysis.py`
**소요**: 30분
**의존성**: Commit 3

### 변경 1: 기본 출력에 sub-cast 섹션 추가

기존 `Cast` 섹션 다음에:

```
Sub-casts (Ultimatte ambient/direct insight, measurement only):
  Ambient        : (+0.022, +0.063)  conf 0.87
  Direct         : (+0.025, +0.066)  conf 0.85
   또는 'unavailable' (bright cue dead, weight < 0.1)
```

NaN 처리:
```python
if np.isnan(bg.direct_cast_a):
    print(f"  Direct         : unavailable (bright cue weight {bg.direct_confidence:.3f} < 0.1)")
else:
    print(f"  Direct         : ({bg.direct_cast_a:+.4f}, {bg.direct_cast_b:+.4f})  conf {bg.direct_confidence:.3f}")
```

### 변경 2: `--rgb-zones` flag 추가

```python
parser.add_argument(
    "--rgb-zones",
    action="store_true",
    help="Print RGB zone cast measurements (split-toning diagnostic)",
)
```

On 시 출력:

```
RGB zone cast (sRGB 0~1, diagnostic):
  Shadow         : R 0.123  G 0.105  B 0.082
  Midtone        : R 0.418  G 0.385  B 0.312
  Highlight      : R 0.823  G 0.741  B 0.582
```

### 변경 3: `--cues` 출력에 sub-cast 산출 근거 추가 (선택)

```
Sub-cast computation:
  Ambient = gw + dom weighted average
    gw  weight: 0.500,  contribution: (+0.012, +0.025)
    dom weight: 0.850,  contribution: (+0.030, +0.075)
    → ambient: (+0.022, +0.057), conf 0.900
  Direct = bn cue
    bn weight: 0.045  → BELOW _DIRECT_MIN_WEIGHT (0.1) → unavailable
    또는: bn weight: 0.850  → direct: (+0.025, +0.066), conf 0.850
```

### 합격 기준

- 8 BG 모두 inspect 출력 정상 (NaN 처리 포함)
- `--rgb-zones` flag on/off 모두 정상
- `--cues` 출력에 ambient/direct 산출 근거 명시 (구현 시)

#### Commit message
```
feat(inspect): show sub-casts and RGB zones

- Default output: ambient/direct sub-cast section with NaN handling
- --rgb-zones flag: split-toning diagnostic table
- --cues output (optional): sub-cast computation breakdown
```

---

## Commit 5: phase1_summary.md 갱신

**대상**: `phase1_summary_260429.md`
**소요**: 1시간 (8 BG 재측정 포함)
**의존성**: Commit 1-4 완료

### 갱신 항목

#### 1. §3.1 측정 데이터 표 갱신 (확장 컬럼)

```markdown
### 3.1 측정 데이터 (Phase 1.5, 260430 재측정)

| BG | Single cast (a, b) | Conf | Ambient (a, b) | Amb conf | Direct (a, b) | Dir conf |
|---|---|---|---|---|---|---|
| Alpine lake     | 측정값 | 측정값 | 측정값 | 측정값 | 측정값 | 측정값 |
| Brick gallery   | ... |
| Garden arch     | ... |
| Sunset beach    | ... |
| Golden landscape| ... |
| Dining room     | (+0.023, +0.064) | **0.9X** | ... | ... | NaN | <0.1 |
| Xmas tree       | ... |
| Green wall      | ... |

**핵심 변화**:
- Dining room conf 0.0 → 0.9X (bug fix 검증)
- Sub-cast 분리 측정 추가
```

#### 2. 5-point tone anchor 8 BG 재측정

```markdown
### 3.3 5-point tone anchor 측정 (Phase 1.5, 260430)

| BG | L_black | L_shadow | L_mid | L_highlight | L_white |
|---|---|---|---|---|---|
| Alpine lake     | ... | ... | ... | ... | ... |
| ... |

**관찰**:
- Sunset, Xmas tree: dynamic range 넓음 (p1 ↔ p99 거리 > 0.6)
- 모든 BG monotonic (sanity 통과)
```

#### 3. RGB zone 측정값 별도 표

```markdown
### 3.4 RGB zone cast 측정 (Phase 1.5, 260430, diagnostic)

| BG | Shadow (R,G,B) | Midtone (R,G,B) | Highlight (R,G,B) |
|---|---|---|---|
| Alpine lake     | ... | ... | ... |
| ... |
```

#### 4. §4.1 confidence bug 항목 변경

```markdown
### 4.1 Confidence weight bug ✅ FIXED (260430)

이전 _cue_agreement는 weight 무시하고 모든 pair 동등 평균 → 약한 cue가
강한 cue들의 일치를 깎았다. Dining room 케이스 (gw+dom 일치 + bn 사실상
비활성)에서 conf 0.0 출력.

**수정**: weight product를 가중치로 사용. 약한 cue 자동 감쇠.
**검증**: dining_room 0.85+ 확인. 8 BG 카탈로그 회귀 통과.
**관련 commit**: `fix(color_analysis): weight-aware cue agreement`
```

#### 5. 신규 §8 추가

```markdown
## 8. Phase 1.5 추가 측정 인프라 (260430)

### 8.1 Ambient/Direct sub-cast
Ultimatte 12 Ambient/Direct Light 분리 통찰의 사전 측정.
- gw + dom 가중평균 = ambient (확산 환경광)
- bn 단일 = direct (직접광 / 흰 표면이 받는 illuminant)
- 측정만, Phase 2 cast_match는 단일 cast 유지
- 향후 v1.7+ split-toning 도입 시 활용

**8 BG 검증 결과**: §3.1 표 참조.
- 단일 illuminant (Alpine, Green wall): ambient ≈ direct
- Mixed (Sunset, Landscape): ambient ≠ direct, 거리 > 0.02
- No bright neutral (Dining): direct = NaN

### 8.2 RGB zone cast
sRGB R/G/B를 Oklab L zone weight로 평균.
- 9 값 (3 zones × 3 channels)
- Nuke split-toning workflow와 직접 비교 reference
- v1.7+ split-toning cast_match가 직접 소비 가능
- 측정값 §3.4 표 참조
```

### 합격 기준

- [ ] §3.1 표 갱신 완료 (8 BG sub-cast 포함)
- [ ] §3.3 5-point anchor 표 추가 (이전 3-point 데이터 대체)
- [ ] §3.4 RGB zone 표 추가
- [ ] §4.1 "FIXED" 표시
- [ ] §8 신규 섹션 추가

#### Commit message
```
docs(phase1_summary): update for Phase 1.5 measurements

- §3.1: add sub-cast columns, update confidence values
- §3.3: 5-point tone anchor table (replaces 3-point legacy)
- §3.4: RGB zone cast table (split-toning diagnostic)
- §4.1: mark confidence bug as FIXED
- §8: new section explaining Phase 1.5 infrastructure
```

---

## 종합 합격 기준

### 단위 테스트
```bash
pytest validation/test_color_analysis.py -v
```
**31 tests pass** (기존 19 + Commit 1: 5 + Commit 2: 4 + Commit 3: 3)

### 8 BG 카탈로그 회귀
- ✅ Alpine lake confidence **0.9+ 유지**
- ✅ **Dining room confidence 0.85+** (bug fix 핵심)
- ✅ Sunset beach confidence **< 0.5** (over-correction 방지)
- ✅ 모든 BG 5-point anchor monotonic
- ✅ Sunset, Xmas tree에서 dynamic range 넓음 (p1↔p99 거리 > 0.6)

### Sub-cast 직관 검증
- ✅ Alpine: ambient ≈ direct (single illuminant, 거리 < 0.02)
- ✅ Sunset: ambient ≠ direct (거리 > 0.02, mixed)
- ✅ Dining room: direct = NaN (bright cue 비활성)

### RGB zone 측정
- ✅ 균일 회색 BG: 모든 zone RGB ≈ 0.5
- ✅ Split-toned 합성 BG: shadow B > R, highlight R > B
- ✅ 8 BG 모두 정상 범위 출력 (0~1, NaN 없음)

### 코드 품질
- [ ] mypy / pyright 통과 (있는 경우)
- [ ] ruff / black / formatter 통과
- [ ] inspect 도구 8 BG 모두 정상 출력 + flag 동작

### Git history
- [ ] 5 commits 분리 (bug fix / sub-cast / RGB zone / inspect / docs)
- [ ] 각 commit message 의도 명확
- [ ] 각 commit 직후 모든 테스트 통과 (atomic, bisectable)

---

## 위험 요소

### 1. `_estimate_wb_cast` 시그니처 변경
- 4-tuple → 6-tuple. 호출처가 `analyze_bg` 한 곳뿐인지 사전 점검 (§0)에서 grep으로 확인.
- 외부 호출처 있으면 Commit 2 영향 범위 확장.

### 2. `luminance_zone_weights` 시그니처
- `colorspace.luminance_zone_weights(L)` → `(shadow_w, midtone_w, highlight_w)` 가정.
- 실제 시그니처 다르면 Commit 3 함수 본체 적응.

### 3. NaN 전파
- `direct_cast_a/b`가 NaN이면 downstream 산술 위험.
- Phase 2 cast_match는 단일 cast (cast_a, cast_b) 사용 → NaN 노출 안 됨, 안전.
- inspect 도구 출력에서 NaN 처리 명시 (`np.isnan` 체크 후 'unavailable').
- 향후 sub-cast 활용 시 NaN 처리 정책 별도 결정 (v1.7+).

### 4. test helper 부재
- `_synth_uniform_cast_bg`, `_synth_sunset_bg`, `_synth_split_toned_bg`는 spec.
- 기존 `validation/test_color_analysis.py` helper 재사용 권장.
- 없으면 Oklab → sRGB round-trip으로 신설:
  ```python
  def _synth_uniform_cast_bg(a_target, b_target, size=512):
      L = np.full((size, size), 0.5, dtype=np.float32)
      a = np.full((size, size), a_target, dtype=np.float32)
      b = np.full((size, size), b_target, dtype=np.float32)
      oklab = np.stack([L, a, b], axis=-1)
      return colorspace.oklab_to_srgb(oklab)
  ```

### 5. Phase 2 진입 호환성
- BgColorAnalysis 필드 15개 추가는 frozen dataclass라 backward compatible.
- 기존 사용처 (Phase 2 cast_match가 cast_a/cast_b/cast_confidence만 사용)는 영향 없음.
- preset JSON에 baked되지 않으므로 마이그레이션 불필요 (v1.6 plan 7.2(b) 결정).

---

## 다음 단계

Phase 1.5 완료 후 **skin sub-mask 휴리스틱** 작업:

1. `utils/skin_mask.py` 신설 — Oklab hue 기반 휴리스틱 (얼굴/목/팔/어깨)
2. 8 BG + 인물 합성 샘플로 skin pixel a/b/L 분포 측정
3. plateau 파라미터 결정 (a 범위, b 범위, L 임계)

skin sub-mask는 Phase 1.5와 의존성 없음 → 병렬 가능.
완료 후 **Phase 2** (tone_match + cast_match + skin_restore) 코딩 진입.
