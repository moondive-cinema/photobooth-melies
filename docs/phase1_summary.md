# Phase 1 + Phase 1.5 색상 측정 인프라 — 종합 정리

**작성일**: 2026-04-30
**상태**: Phase 1.5 완료 (Commits 2-5), Commit 1 deferred to v1.7+
**관련 코드**: `src/compositing_proto/core/color_analysis.py`
**관련 테스트**: `validation/test_color_analysis.py` (26 tests)
**검증 도구**: `tools/verify_bg_catalog.py`, `tools/inspect_color_analysis.py`

이 문서는 Phase 1 baseline + Phase 1.5 추가 인프라(ambient/direct sub-cast,
RGB zone cast)의 종합 정리. Phase 2 진입 전 측정값 baseline 기록 + 향후
v1.7+ 검토 항목 정리.

---

## 1. 측정 인프라 구조

### 1.1 BG 분석 (`analyze_bg`)

입력: `bg_srgb` (H×W×3 sRGB float [0,1])
출력: `BgColorAnalysis` (frozen dataclass, 24 필드)

| 그룹 | 필드 | 의미 |
|---|---|---|
| Cast (Phase 1) | `cast_a`, `cast_b`, `cast_confidence` | Oklab 평균 cast (4-cue 가중평균) |
| Tone (Phase 1) | `L_black`, `L_shadow`, `L_mid`, `L_highlight`, `L_white` | 5-point percentile (1/20/50/80/99) |
| Variance (Phase 1) | `chroma_variance` | Oklab a/b 분산 합 |
| Sub-cast (Phase 1.5) | `ambient_cast_a/b`, `ambient_confidence` | gw + dom 가중평균 |
| Sub-cast (Phase 1.5) | `direct_cast_a/b`, `direct_confidence` | bn cue 직접값 (NaN if dead) |
| RGB zone (Phase 1.5) | `shadow_r/g/b`, `midtone_r/g/b`, `highlight_r/g/b` | Luminance zone 가중 sRGB 평균 |

### 1.2 4-cue WB 추정 (Cheng 2015)

1. **Gray-world**: 전체 평균 a, b. 항상 활성, fixed weight 0.5.
2. **Bright-neutral**: 상위 5% 밝기 영역 평균. weight = chroma / 0.05.
3. **Dominant**: Oklab a/b 32×32 histogram peak. weight = peak fraction / 0.05.
4. **Chroma variance**: a, b 분산 합 (단색 BG ≈ 0).

가중평균: `cast = (gw·w_gw + bn·w_bn + dom·w_dom) / Σw`
Confidence: 활성 cue 간 (a,b) 거리 평균을 0.03 임계로 정규화.

---

## 2. Phase 1.5 신규 인프라

### 2.1 Ambient/Direct sub-cast 분리

**근거**: Ultimatte 12 Ambient/Direct Light 분리 통찰.

- **Ambient** = `gw + dom` 가중평균 (확산 환경광 평균)
- **Direct** = `bn` 직접값 (흰 표면이 받는 직접광)
- 두 값이 다르면 mixed lighting (sunset의 sky vs sun)

`direct_cast` NaN 조건: `bright_neutral` cue weight < `_DIRECT_MIN_WEIGHT` (0.1).
즉 highlight 영역 chroma < 0.005일 때 direct cue 신호 없음.

**Phase 2 사용**: 안 함. cast_match는 단일 cast 그대로 사용. 측정만 노출.
**v1.7+ 활용**: split-toning 또는 zone-별 cast 도입 시 직접 활용.

### 2.2 RGB zone cast

`luminance_zone_weights(L)` (cast_match와 동일) 으로 BG의 R/G/B sRGB
weighted mean을 zone별로 측정. 9 필드 (3 zones × 3 channels).

**용도**: Nuke split-toning workflow 직접 비교 reference.
**Phase 2 사용**: 안 함. Diagnostic 전용.
**v1.7+ 활용**: split-toning cast_match가 직접 입력으로 사용 가능.

---

## 3. 8 BG 카탈로그 측정값 (260430)

검증: `uv run python tools/verify_bg_catalog.py report`

### 3.1 Cast / Sub-cast

| BG | Single (a, b) | Conf | Ambient (a, b) | Amb conf | Direct (a, b) | Dir conf |
|---|---|---|---|---|---|---|
| alpine_lake     | (-0.006, -0.012) | 0.94 | (-0.007, -0.012) | 1.00 | (-0.005, -0.010) | 0.23 |
| brick_gallery   | (+0.013, +0.008) | 0.27 | (+0.014, +0.008) | 1.00 | NaN              | 0.03 |
| garden_arch     | (-0.014, +0.034) | 0.41 | (-0.016, +0.034) | 1.00 | (-0.009, +0.035) | 0.73 |
| sunset_beach    | (+0.025, +0.067) | 0.00 | (+0.044, +0.054) | 1.00 | (-0.003, +0.088) | 1.00 |
| golden_landscape| (-0.014, +0.045) | 0.00 | (-0.015, +0.051) | 1.00 | (-0.004, +0.013) | 0.27 |
| dining_room     | (+0.023, +0.064) | 0.00 | (+0.024, +0.066) | 1.00 | NaN              | 0.05 |
| xmas_tree       | (+0.066, +0.071) | 0.00 | (+0.068, +0.073) | 1.00 | NaN              | 0.04 |
| green_wall      | (+0.002, +0.015) | 0.36 | (+0.003, +0.015) | 1.00 | NaN              | 0.05 |

**관찰**:
- Single illuminant (Alpine, Garden): ambient ≈ direct (거리 < 0.02)
- Mixed lighting (Sunset, Golden): ambient ≠ direct (거리 0.04~0.06, "split-toning 후보")
- No bright neutral (Brick, Dining, Xmas, Green): direct = NaN
- Confidence는 §4.1 deferred 항목 참조 (현재 의미 모호)

### 3.2 5-point Tone Anchor

| BG | L_black | L_shadow | L_mid | L_highlight | L_white | Dynamic range |
|---|---|---|---|---|---|---|
| alpine_lake     | 0.266 | 0.443 | 0.679 | 0.899 | 0.977 | 0.711 |
| brick_gallery   | 0.190 | 0.386 | 0.680 | 0.856 | 0.988 | 0.798 |
| garden_arch     | 0.120 | 0.274 | 0.437 | 0.684 | 0.969 | 0.849 |
| sunset_beach    | 0.182 | 0.448 | 0.591 | 0.729 | 0.912 | 0.730 |
| golden_landscape| 0.283 | 0.403 | 0.593 | 0.758 | 0.904 | 0.621 |
| dining_room     | 0.347 | 0.619 | 0.696 | 0.831 | 1.000 | 0.653 |
| xmas_tree       | 0.126 | 0.297 | 0.491 | 0.768 | 0.985 | 0.859 |
| green_wall      | 0.192 | 0.456 | 0.735 | 0.866 | 0.976 | 0.784 |

**관찰**:
- 모든 BG monotonic (sanity 통과)
- xmas_tree, garden_arch가 dynamic range 가장 넓음 (0.85+, 강한 contrast 매칭 필요)
- golden_landscape, dining_room이 가장 좁음 (0.62~0.65, soft midtone-heavy BG)

### 3.3 RGB Zone Cast (diagnostic)

| BG | Shadow (R,G,B) | Midtone (R,G,B) | Highlight (R,G,B) |
|---|---|---|---|
| alpine_lake     | (0.155, 0.138, 0.149) | (0.399, 0.427, 0.443) | (0.794, 0.855, 0.886) |
| brick_gallery   | (0.139, 0.108, 0.104) | (0.535, 0.401, 0.377) | (0.889, 0.834, 0.824) |
| garden_arch     | (0.079, 0.099, 0.027) | (0.330, 0.375, 0.199) | (0.810, 0.819, 0.677) |
| sunset_beach    | (0.140, 0.087, 0.020) | (0.577, 0.400, 0.287) | (0.932, 0.742, 0.415) |
| golden_landscape| (0.063, 0.194, 0.193) | (0.365, 0.443, 0.380) | (0.770, 0.763, 0.656) |
| dining_room     | (0.165, 0.118, 0.051) | (0.670, 0.514, 0.335) | (0.875, 0.788, 0.676) |
| xmas_tree       | (0.147, 0.063, 0.034) | (0.510, 0.311, 0.188) | (0.847, 0.835, 0.826) |
| green_wall      | (0.103, 0.096, 0.050) | (0.473, 0.455, 0.365) | (0.836, 0.805, 0.760) |

**관찰**:
- 모든 zone luminance monotonic (S < M < H, sanity 통과)
- Sunset highlight: R 0.93 vs B 0.41 (강한 warm split, 전형적 sun cast)
- Golden landscape shadow: G/B 0.19, R 0.06 (cool green shadow split)
- 모든 BG: 0~1 범위, NaN 없음

---

## 4. 알려진 한계와 deferred 항목

### 4.1 Confidence 알고리즘 의미적 모호성 (deferred to v1.7+)

이전 분석에서 dining_room conf 0.0을 "bug"로 framing했으나, 재검토 결과
이는 알고리즘 자체의 의미적 모호성에서 비롯된 것:

**문제의 본질**:
- cue weight의 의미가 모호 — "측정 신뢰도"인지 "측정된 cast 강도"인지
- weight 작은 cue를 무시할 학술적 정당성이 명확하지 않음
- dining_room 케이스: gw+dom (warm) vs bn (무채색)은 진짜 disagreement
  일 수도 있음 (sun/sky split-toning과 같은 구조)

**Phase 1.5 결정**:
- Confidence가 현재 합성 파이프라인에서 사용되지 않음
- 알고리즘 의미 재정의 없이 fine-tuning 무의미
- 1차 weight-aware product fix 자체도 미적용 (의미적 정당성 부족)
- **알고리즘 그대로 유지, 향후 confidence 활용 정책 결정 시 재검토**

**v1.7+ 검토 항목** (§5.3 연계):
- weight 의미 명확화 (신뢰도 vs 강도)
- 3-tier 신호 분리 (cast_strength / cast_consensus / cast_is_mixed)
- cast_match가 confidence를 어떻게 사용할지 정책 결정 후 재설계

### 4.2 Bright-neutral cue의 영역 정의 한계 (8 BG 카탈로그에서 확인됨)

**문제**: percentile 기반 영역 정의로 실제 흰 표면을 못 잡는 케이스 다수.

**dining_room 결정적 증거**:
- RGB zone highlight: (0.875, 0.788, 0.676) — R/B 비 1.30, 명확한 warm cast
- 그러나 bn cue chroma 0.0023 (거의 0) → direct conf 0.05 → NaN 출력
- 8 BG 중 4개(brick/dining/xmas/green)에서 direct = NaN, 그러나 RGB zone
  highlight를 보면 모두 cast 신호 있음 — bn cue가 실제 흰 표면을 놓침

**원인 가설**:
- 상위 5% L percentile = "가장 밝은 픽셀" ≠ "흰 표면"
- Sensor saturation (또는 LED 직접 발광) 영역 포함 시 chroma 측정값 0에 수렴
- 진짜 흰 벽/천장이 상위 5% 밖에 있을 수 있음
- Weight = chroma → 진짜 무채색 흰 표면이면 weight 작아져서 cue 죽음 (
  의미적으로는 정합하나 실제 cast 받은 흰 표면 검출에는 부적합)

**v1.7+ 우선순위 격상 — 객체 검출 기반 WB 측정 도구 도입 시급**:

휴리스틱 cue의 본질적 한계 — "픽셀 통계만으로는 의미 영역 검출 불가". 
§5.3 / §6.3 검토 후보를 deferred에서 high priority로 격상:

1. **Semantic_Color_Constancy** (Afifi): skin/sky/grass/wall segmentation
   prior 활용. dining_room의 "흰 천장" 같은 의미 영역 직접 식별.
2. **Deep_White_Balance / WB_sRGB**: patch-level illuminant 추정. AI BG에
   대한 domain gap 검증 필요.
3. **Memory color** segmentation: skin/sky/grass처럼 hue가 알려진 영역에서
   역으로 illuminant 추정.

**Phase 2 영향 없음**: cast_match는 ambient (gw + dom 가중평균) 사용, 이는
정상 동작 검증됨. direct sub-cast가 NaN인 BG도 ambient만으로 충분.

**Phase 2 완료 후 v1.7 첫 항목으로 진행 권장.**

### 4.3 Dominant cue 작은 이미지 noisy

32×32=1024 bins → 작은 이미지(<512²)에서는 unstable.
프로토타이핑 단계에서는 무시; 프로덕션 입력은 항상 ≥1080p.

---

## 5. v1.7+ 로드맵 후보

### 5.1 객체 검출 기반 WB 측정 도구 ★ HIGH PRIORITY (260430 격상)
§4.2 참조. 휴리스틱 4-cue가 실제 흰 표면 검출에 한계 확인됨.
v1.7 첫 항목으로 진행.

### 5.2 Split-toning cast_match
RGB zone cast (§3.3) + Ambient/Direct sub-cast (§3.1)를 활용.
- shadow는 ambient 쪽으로, highlight는 direct 쪽으로 zone-별 cast 적용
- Sunset, golden_landscape처럼 mixed lighting BG에서 자연스러움

### 5.3 Skin sub-mask 통합 (Phase 1.5와 병렬, 의존성 없음)
Oklab hue 기반 휴리스틱 (얼굴/목/팔/어깨).
8 BG + 인물 합성 샘플로 skin pixel a/b/L 분포 측정 → plateau 임계 결정.

### 5.4 Confidence 정책 재정의
§4.1 참조. weight 의미 명확화 + 3-tier 신호 분리.

---

## 6. 변경 이력

| 날짜 | 변경 | 관련 commit |
|---|---|---|
| 2026-04-30 | Phase 1 baseline 임포트 | `chore: import Phase 1 color_analysis baseline` |
| 2026-04-30 | Ambient/Direct sub-cast 노출 | `feat(color_analysis): expose ambient/direct sub-casts` |
| 2026-04-30 | RGB zone cast 측정 | `feat(color_analysis): RGB zone cast measurements` |
| 2026-04-30 | Inspect 도구에 sub-cast/zone 출력 | `feat(inspect): show sub-casts and RGB zones` |
| 2026-04-30 | 8 BG 검증 시 bn cue 영역 한계 확인 — §4.2 갱신, 객체 검출 WB 도구 우선순위 격상 | (untracked docs) |

**Commit 1 (confidence weight bug fix)**: deferred to v1.7+ (§4.1).

---

## 7. 다음 단계

Phase 1.5 완료 → **Phase 2 진입 가능**:
1. tone_match (5-point Oklab L spline)
2. cast_match (단일 cast, ambient/direct 미사용)
3. skin_restore (Phase 1.5 skin sub-mask 통합 후)

**Phase 2 입력**: `BgColorAnalysis.cast_a/b`, `L_black~L_white`, `chroma_variance`만 사용.
신규 sub-cast/zone 필드는 v1.7+에서 사용 예정.
