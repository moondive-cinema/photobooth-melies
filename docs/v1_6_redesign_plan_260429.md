# Compositing Pipeline v1.6 재설계 작업 계획서

작성일: 2026-04-29
대상: v1.5 코드 → v1.6 재설계
방식: 모듈 단위 검토 후 도출된 구조적 변경 사항 정리

---

## 1. 핵심 결정 — Pipeline 구조

### v1.5 (현재)
```
L1 tone_curve → L2 saturation → L3 ambient → L3.5 skin_adapt → L4 edge → finishing
```

### v1.6 (목표)
```
[합성 파이프라인]
Stage 1: Match            환경 정합 (tone + cast)
Stage 2: Compositing      엣지 통합 + alpha composite
   ↓ 합성 완료
   
[Post-processing — 모두 옵션, 합성 결과 위에서]
1. Skin Beautify   인물 가공 (사실적 인물 위에)
2. Look            BG 룩 (전체 톤/색)
3. Glow/Halation   광학 효과
4. Grain           최종 노이즈
```

**핵심 분리**:
- 합성 파이프라인 = "FG가 BG에 자연스럽게 들어가게" (자동, 모든 합성에 공통)
- Post-processing = "의도적 변형, 표현, 효과" (옵션, 합성 결과 위에서)

**Post-processing 내부 순서**:
- Beauty가 먼저: 사실적 인물 위에 룩 입혀야 자연스러움
- Look 다음: 룩이 전체 톤/색 결정
- Glow 다음: 광학 효과는 색 작업 후
- Grain 마지막: 노이즈는 항상 마지막

---

## 2. Stage별 책임

### Stage 1 — Match (환경 정합)
**역할**: FG의 톤과 색조를 BG에 정합

- **tone_match**: L 채널 3점 매칭 (Black / Mid / White)
- **cast_match**: a, b 채널 (Yellow-Blue 색온도 + Green-Magenta 틴트)
- WB 기반 cast 추정 (BG 평균이 아닌 "장면 안의 중성")
- skin_damping 제거 (정합에 피부 보호는 모순)
- alpha gating은 cast_match에서 유지

### Stage 2 — Compositing
**역할**: 엣지 통합 + alpha composite (Wright 표준)

- Edge extend (despill)
- Alpha over (premultiplied)
- Light wrap (BG가 FG 안쪽으로 물듦)
- Edge blend (RGBA 전체 blur, alpha matte feathering)

### Post-processing (별도 모듈군, 모두 옵션)

**1. Skin Beautify** — 인물 가공 (beauty work)
- 사실성 복원이 아니라 매력적 마감
- 피부 톤/매끄러움, 잡티/홍조 정리, 디에이징(옵션)
- 합성 결과 sRGB 위에서 작동
- 세부 알고리즘은 별도 검토

**2. Look** — BG-specific 룩
- 단일 LUT / Lift-Gain-Gamma / .cube 파일
- 빈티지/시네마틱/흑백 등
- Default identity, BG 카테고리 늘 때 활성화

**3. Glow/Halation** — 광학 효과
- BG 빛이 FG 바깥으로 spill (Wright Final 단계)
- 백라이트 BG에서 활성화
- edge_processing에서 분리

**4. Grain** — 최종 노이즈
- 3-way 모드: bg_residual / uniform / intentional_film
- 항상 마지막 (모든 색 작업 후)


---

## 3. 모듈 변경 매핑

| v1.5 모듈 | v1.6 운명 | 이유 |
|---------|---------|------|
| `colorspace.py` | **유지** (작은 보강) | 기초 변환, 견고 |
| `bg_analyzer.py` | **확장 재설계** → `BgColorAnalysis` | WB 기반 cast + 분포 특성 + FG 측정 |
| `booth_config.py` | **dead module** | cast_match 단순화로 사용처 0 |
| `tone_curve.py` | **재설계** → `tone_match.py` | 5-point grade → 3점 매칭 |
| `saturation.py` | **폐기** | 비표준 grade 도구. 책임 분산 |
| `ambient_adapt.py` | **단순화 + 리네임** → `cast_match.py` | 17 → 6 파라미터, sky/ground 분해 폐기 |
| `skin_adapt.py` | **재설계 + 위치 이동** → `skin_beautify.py` (Post-processing) | 보호 → beauty work |
| `edge_processing.py` | **정리** | Wright 표준 용어, glow 분리, premul 전환 |
| `finishing.py` | **폐기** | grain은 post-processing으로, zone LUT 폐기 |
| `compositor.py` | **단순화** | 200 → ~120줄, post-processing 외부 분리 |
| `comp_dev_server.py` | **호환 업데이트** | v1.6 모듈 따라 |

신설 모듈:
- `tone_match.py` (Stage 1)
- `cast_match.py` (Stage 1)
- `skin_beautify.py` (Post-processing)
- `look.py`, `glow.py`, `grain.py` (Post-processing)

---

## 4. 작업 항목 (우선순위 순)

### Phase 1: 측정 인프라 (선행 작업)

**작업 1 — `BgColorAnalysis` 재설계**

목표: WB 기반 cast + FG 측정 + 분포 특성을 한 모듈에서

```python
@dataclass
class BgColorAnalysis:
    # 색조 (cast_match 자동 입력)
    cast_a: float           # WB 추정값
    cast_b: float
    cast_confidence: float  # 자동 검출 신뢰도
    
    # zone별 chroma (saturation 폐기되어 사용 줄어들지만 유지)
    chroma_shadow, chroma_midtone, chroma_highlight: float
    
    # luminance 분포 (tone_match)
    L_p10, L_p50, L_p90: float
    
    # 분포 특성
    chroma_variance: float
    is_multimodal: bool
    dominant_hue_deg: float
```

WB 추정 알고리즘 (multi-cue):
- Gray world (전체 평균)
- Bright neutral (구름/흰벽 자동 검출)
- Dark neutral (그림자 자동 검출)
- Memory color (선택, segmentation 가용 시)
- Confidence 가중 평균

FG 측정:
```python
@dataclass
class FgColorAnalysis:
    L_black: float    # FG의 가장 어두운 점 (p1 또는 percentile)
    L_mid:   float    # 중간 톤
    L_white: float    # 가장 밝은 점
    skin_chroma_range: tuple  # 피부 영역 chroma 분포
```

**선행 사항**: 없음 (다른 작업의 기반)

---

### Phase 2: Stage 1 신설 (Match)

**작업 2 — `tone_match.py` 신설**

목표: 5-point spline → 3점 자동 매칭

```python
@dataclass
class ToneMatchPreset:
    match_strength: float = 1.0   # 0=비활성, 1=완전 매칭
    # skin_damping 없음
```

알고리즘:
```python
control_points = [
    (fg.L_black,  bg.L_p10),    # FG 검정 → BG 검정에 맞춤
    (fg.L_mid,    bg.L_p50),
    (fg.L_white,  bg.L_p90),
]
LUT = monotonic_spline(control_points)   # PCHIP 또는 monotonic Catmull-Rom
```

주의:
- monotonic spline 사용 (단조성 보장, contrast 깨짐 방지)
- match_strength=0이면 identity (skip path)
- Anchor는 float (양자화 손실 회피)
- Stage 2 atmospheric은 검증 후 추가 결정 — 현재 Stage 1만 구현

**선행**: 작업 1

**작업 3 — `cast_match.py` 신설** (ambient_adapt 단순화 + 리네임)

목표: 17 → 6 파라미터

```python
@dataclass
class CastMatchPreset:
    a: float = 0.0
    b: float = 0.0
    strength_shadow:    float = 0.75
    strength_midtone:   float = 0.25
    strength_highlight: float = 0.0
    skin_damping:       float = 0.4   # cast는 피부 hue에 매우 민감, 유지
```

자동 입력:
```python
preset.cast.a = bg_analysis.cast_a
preset.cast.b = bg_analysis.cast_b
```

알고리즘 (~30줄):
```python
def apply_cast_match(fg_oklab, skin_mask, preset, alpha=None):
    if preset.a == 0.0 and preset.b == 0.0:
        return fg_oklab.copy()
    
    L = fg_oklab[..., 0]
    shadow_w, midtone_w, highlight_w = luminance_zone_weights(L)
    lum_strength = (shadow_w * preset.strength_shadow + 
                    midtone_w * preset.strength_midtone + 
                    highlight_w * preset.strength_highlight)
    
    skin_gate = 1.0 - skin_mask * preset.skin_damping
    alpha_gate = alpha if alpha is not None else np.ones_like(L)
    eff = lum_strength * skin_gate * alpha_gate
    
    result = fg_oklab.copy()
    result[..., 1] += preset.a * eff
    result[..., 2] += preset.b * eff
    return result
```

주의:
- alpha gating 필수 (매팅 잔여 처리)
- skin_damping (a, b) 분리 가능성 검증 (피부는 a에 더 민감)
- Zone strength default 임의값 검증 후 확정
- (a, b) 절대값에 사용자 가이드 코멘트 ("약간 cool" 등)

**선행**: 작업 1

---

### Phase 3: Premultiplied alpha 전환 (인프라 작업)

**작업 4 — Premultiplied alpha 일괄 전환**

목표: VFX 표준 (OpenEXR/Nuke 호환)

변환 위치: pipeline 입구
```python
def run(self, input):
    fg_premul = input.fg * input.alpha[..., np.newaxis]  # 한 번만
    # 이후 모든 작업이 premul 가정
```

영향 범위:
- Edge processing (alpha over, blur 정확도 향상)
- Stage 1, 3 (RGB만 작업, alpha 자동 보호)
- Pipeline 출구 unpremul (선택, 합성 후 alpha=1이라 보통 불필요)

위험:
- Straight 가정 코드가 silent bug 만들 수 있음 (예: `RGB / alpha` 추정)
- 일괄 전환 권장 (점진적 mismatch 위험)

**선행**: 없음 (독립). 그러나 작업 5 (edge processing)와 같이 진행 권장

---

### Phase 4: Stage 2 정리 (Compositing)

**작업 5 — `edge_processing.py` 정리**

목표: Wright 표준 + premul + glow 분리

용어 정정:
- 현재 `bleed` → `light_wrap` (Wright 표준)
- 현재 `_edge_blur` → `edge_blend` (Wright 표준)
- 현재 `apply_light_wrap` 안의 wrap 부분 → glow/halation으로 분리 (Post-processing)

알고리즘 정정:
- Edge blend가 RGBA 전체 blur (alpha 채널도 blur, matte feathering)
- 엣지 영역 inner_edge로 한정 (wrap band 제거, glow 분리되면 자동 해소)
- Premul 가정

```python
@dataclass
class EdgePreset:
    extend_radius_px: int = 5
    
    wrap_intensity: float = 0.3       # Wright 표준 light wrap
    wrap_radius_px: int = 4
    wrap_skin_damp: float = 0.6
    
    edge_blend_px: float = 0.8
```

5개 파라미터 (현재 10개에서 절반).

주의:
- 해상도 의존 magic number 정규화 (4K/1080p)
- Alpha 양자화 (uint8) 검증 — scipy.ndimage로 float 유지 검토
- 결과로 RGB + alpha 모두 반환 (matte feathering)

**선행**: 작업 4 (premul)

---

### Phase 5: 폐기 작업

**작업 6 — `saturation.py` 폐기**
- 책임이 표준 VFX 워크플로우에 매핑 안 됨
- 합성 정합은 Stage 1, 룩은 Post-processing (look)
- 코드 폐기, preset에서 제거

**작업 7 — `ambient_adapt.py` 폐기 (cast_match로 대체됨)**
- 작업 3 완료 후 폐기

**작업 8 — `booth_config.py` dead module**
- cast_match 단순화로 사용처 0
- effect_light 미래 도입 시 부활 가능
- 당분간 import만 끊기

**작업 9 — `finishing.py` 폐기**
- grain은 Post-processing으로 분리
- zone LUT 폐기 (정합/스타일 양쪽 모두 정당성 잃음)
- 코드 폐기

**선행**: 위 작업들 완료 후

---

### Phase 6: Post-processing 모듈군

**작업 10 — `skin_beautify.py` 신설** (skin_adapt 재설계 + 위치 이동)

목표: 사실성 복원이 아닌 매력적 마감 (beauty work). Post-processing 첫 모듈.

```python
@dataclass
class SkinBeautyPreset:
    enabled: bool = False
    
    # Hue 보호 (환경 cast로 비현실적 hue 방지)
    hue_protect: bool = True
    hue_min_deg: float = 25.0
    hue_max_deg: float = 75.0
    
    # Chroma clamp (피부톤별 동적)
    chroma_clamp_dynamic: bool = True
    chroma_clamp_strength: float = 0.5
    
    # Beauty work (향후)
    blemish_removal: float = 0.0
    smoothing: float = 0.0
    de_aging: float = 0.0
```

위치: 합성 후 sRGB 단계, Post-processing 첫 단계
세부 알고리즘은 검증 후 결정 (피부톤 다양성 처리, hue 검출 등)

**작업 11 — `look.py` 신설** (옵션)

```python
@dataclass
class LookPreset:
    enabled: bool = False
    
    # 단일 1D LUT 또는 .cube 파일
    look_lut: list | None = None
    look_lut_path: str | None = None
    
    # 또는 Lift/Gain/Gamma
    lift: float = 0.0
    gain: float = 1.0
    gamma: float = 1.0
    
    # 채도/cast push
    saturation: float = 1.0
    cast_push: tuple[float, float] = (0, 0)
```

Default identity. BG 카테고리 늘 때 활성화.

**작업 12 — `glow.py` 신설** (edge_processing에서 분리)

```python
@dataclass
class GlowPreset:
    enabled: bool = False
    intensity: float = 0.3
    width_px: int = 12
    chroma_damp: float = 0.40
    screen_ratio: float = 0.65
    direction: tuple | None = None  # 백라이트 방향
```

기존 edge_processing의 wrap 코드 이동.

**작업 13 — `grain.py` 신설** (finishing에서 분리)

```python
@dataclass
class GrainPreset:
    enabled: bool = False
    mode: Literal["bg_residual", "uniform", "intentional_film"] = "bg_residual"
    
    strength: float = 0.6
    luminance_color_blend: float = 0.7   # 1=luma only, 0=color only
    fg_only: bool = True
    
    # uniform 모드 파라미터
    uniform_sigma_shadow: float = 0.012
    uniform_sigma_midtone: float = 0.008
    uniform_sigma_highlight: float = 0.005
    
    seed: int | None = None  # None이면 frame ID 기반
```

3-way 모드:
- `bg_residual`: 현재 방식 유지 (자연 BG)
- `uniform`: clean AI BG에서 통제된 grain
- `intentional_film`: 필름 룩 BG에서 grain 보존 + FG 매칭

**Post-processing 내부 순서**:
```
Skin Beautify → Look → Glow → Grain
```

**선행**: 작업 5 (edge_processing 정리)

---

### Phase 7: 오케스트레이터 정리

**작업 14 — `compositor.py` 단순화**

목표: 200 → ~120줄

변경 사항:
- Backward compatibility 코드 폐기 (v1.0/v1.1/v1.2 ambient 호환)
- Zone LUT wrapper 폐기
- finishing 호출 폐기
- booth_config 인자 제거
- CompositingInput/Output dataclass 도입
- `from_bg_image` 자동화 (preset이 BG 분석으로 자동 채워짐)
- **Post-processing은 모두 외부 분리** (Skin Beautify 포함)

```python
@dataclass
class CompositingInput:
    fg: np.ndarray
    bg: np.ndarray
    alpha: np.ndarray
    skin_mask: np.ndarray | None = None
    fg_analysis: FgColorAnalysis | None = None
    bg_analysis: BgColorAnalysis | None = None

@dataclass
class CompositingOutput:
    rgb: np.ndarray
    alpha: np.ndarray
    intermediates: dict | None = None  # debug 시
```

합성 파이프라인 (Stage 1 + 2만):
```python
def run(self, input):
    fg_premul = input.fg * input.alpha[..., np.newaxis]
    
    fg_analysis = input.fg_analysis or analyze_fg(...)
    bg_analysis = input.bg_analysis or analyze_bg(input.bg)
    
    # Stage 1: Match
    fg_oklab = srgb_to_oklab(fg_premul)
    fg_oklab = tone_match.apply(fg_oklab, fg_analysis, bg_analysis, preset.tone)
    fg_oklab = cast_match.apply(fg_oklab, input.skin_mask, preset.cast, input.alpha)
    
    # Stage 2: Compositing
    fg_linear = srgb_to_linear(oklab_to_srgb(fg_oklab))
    bg_linear = srgb_to_linear(input.bg)
    composite, alpha_out = edge.apply(fg_linear, bg_linear, input.alpha, preset.edge)
    
    result = linear_to_srgb(composite)
    return CompositingOutput(result, alpha_out)
```

Post-processing은 별도 함수/모듈에서 호출:
```python
# 사용 예
comp_out = pipeline.run(input)
result = comp_out.rgb

if preset.skin_beauty.enabled:
    result = skin_beautify.apply(result, input.skin_mask, preset.skin_beauty)
if preset.look.enabled:
    result = look.apply(result, preset.look)
if preset.glow.enabled:
    result = glow.apply(result, comp_out.alpha, preset.glow)
if preset.grain.enabled:
    result = grain.apply(result, input.bg, comp_out.alpha, preset.grain)
```

QC 폐기:
- 현재 QC가 실제 품질 측정 못 함 (한계값 magic, 의미 부정확)
- `qc.py` 모듈 자체 폐기
- 추후 정교한 QC 도구 별도 디자인

**선행**: Phase 1~7 완료

**작업 15 — Debug 인프라 개선**

```python
@dataclass
class DebugConfig:
    enabled: bool = False
    intermediate_resolution: tuple[int, int] = (1280, 720)
    full_res_stages: list[str] = field(default_factory=lambda: ["fg", "bg", "composite"])
    crop_regions: list[tuple] = field(default_factory=list)
```

현재 4K × 12단계 ≈ 400MB → 70~80% 절감 가능.

**선행**: 작업 14

---

### Phase 8: dev_server 호환

**작업 16 — `comp_dev_server.py` 업데이트**

- Layer toggle key 변경 (tone_curve → tone_match 등)
- Default preset 갱신 (단순화된 파라미터)
- Stage 시각화 (2단계 합성 + 4개 Post-processing 별도)
- Standalone fallback과 pipeline 모드 통합

**선행**: Phase 1~7 완료

---

## 5. 작업 순서 다이어그램

```
Phase 1 (측정 인프라)
   └─ 작업 1: BgColorAnalysis 재설계
        ↓
Phase 2 (Stage 1 신설)
   ├─ 작업 2: tone_match.py
   └─ 작업 3: cast_match.py
        ↓
Phase 3 (Premul 전환) ←─┐
   └─ 작업 4              │ 작업 5와 묶어서
                          │
Phase 4 (Stage 2 정리) ←─┘
   └─ 작업 5: edge_processing 정리
        ↓
Phase 5 (폐기 작업, 병렬 가능)
   ├─ 작업 6: saturation 폐기
   ├─ 작업 7: ambient_adapt 폐기
   ├─ 작업 8: booth_config dead
   └─ 작업 9: finishing 폐기
        ↓
Phase 6 (Post-processing 모듈군)
   ├─ 작업 10: skin_beautify.py
   ├─ 작업 11: look.py
   ├─ 작업 12: glow.py
   └─ 작업 13: grain.py
        ↓
Phase 7 (오케스트레이터)
   ├─ 작업 14: compositor 단순화
   └─ 작업 15: debug 인프라
        ↓
Phase 8 (dev_server)
   └─ 작업 16: 호환 업데이트
```

---

## 6. 핵심 유의사항

### 설계 원칙

**1. 합성 ≠ Grade**
- 합성: FG가 BG에 자연스럽게 들어가게 (자동, 모든 합성에 공통)
- Grade/Look: 예술적 표현 (별도 단계, BG-specific)
- 한 모듈에 두 책임 섞지 말 것

**2. 정합 메커니즘에 피부 보호 없음**
- skin_damping은 grade 시대 잔재
- 환경 정합에 피부 보호는 모순 (피부도 환경 일부)
- 피부 보호는 Stage 3에서 별도

**3. 측정 인프라 단일 출처**
- BG 측정값은 BgColorAnalysis 한 곳
- FG 측정값은 FgColorAnalysis 한 곳
- 모든 모듈이 이 측정값에서 파라미터 자동 도출

**4. Premultiplied가 표준**
- VFX 표준 (OpenEXR, Nuke, ILM)
- 샘플링/필터링 시 정확도
- v1.6에서 일괄 전환

**5. VFX 표준 용어 사용**
- light wrap = BG가 FG 안쪽으로 물듦 (Wright)
- edge blend = 매팅 엣지 부드럽게 (Wright)
- glow/halation = BG 빛이 FG 바깥으로 spill (Post-processing)

### 코드 작성 시

**1. Magic number 모두 명명된 상수 + 결정 근거 코멘트**
- 0.75 / 0.25 / 0.0 같은 임의값 박지 말 것
- 출처와 검증 결과 명시

**2. Default 값 검증**
- Cast strength, chroma clamp 범위 등은 검증 후 확정
- 임의값으로 박으면 후속 사용자가 같은 임의값으로 시작

**3. 단위/이름 일치**
- "EV offset" 같은 잘못된 이름 사용 금지
- Oklab a, b는 단위가 직관적이지 않음 — 코멘트로 시각적 의미 명시

**4. Identity skip path**
- 모든 모듈은 파라미터=0 또는 enabled=False면 즉시 return
- 디버깅 + 성능 + 명료성

**5. 알고리즘 자체에 책임 단일화**
- 한 함수가 여러 책임 가지면 분리
- 합성과 grade를 한 모듈에 섞지 말 것

### 위험 요소

**1. Backward compatibility**
- 기존 preset JSON은 v1.6과 호환 안 됨
- 마이그레이션 가이드 필요
- 또는 자동 변환 스크립트

**2. Premul 전환 silent bug**
- Straight 가정 코드 (예: `RGB / alpha`)가 잘못 동작
- 일괄 전환 + 모든 사용처 검증

**3. WB 추정 실패 케이스**
- 단색 BG, 모든 영역이 색조 강한 BG에서 자동 검출 어려움
- Confidence 측정 + 수동 fallback 옵션

**4. Skin mask 품질 의존**
- 모든 피부 처리는 mask 정확도가 천장
- BiRefNet-HR 매팅 + 별도 skin segmentation 필요

**5. AI BG의 noise 분포**
- 실제 sensor noise와 다름
- bg_residual grain 모드에서 인공 grain 추출 위험
- uniform 모드 권장

---

## 7. 검증/테스트 계획

각 Phase 완료 시 검증:

**Phase 1**: BG analysis 결과의 일관성
- 동일 BG 반복 분석 시 같은 결과
- WB 추정의 confidence 분포

**Phase 2**: Stage 1 정합 정확도
- BG-FG 측정값이 같으면 변화 없음 (identity)
- 측정값 차이가 클수록 정합 강도 비례

**Phase 3**: Premul 전환
- 모든 합성 결과가 시각적으로 동일 (수학적으로 등가)
- Edge 정밀도 향상 (헤어 desaturation 측정)

**Phase 4**: Edge processing
- Wright 표준 워크플로우와 결과 비교
- Light wrap의 매팅 fringe 제거 효과

**Phase 5~7**: 시각적 검증
- 다양한 BG 카테고리에서 합성 결과
- A/B 비교 (v1.5 vs v1.6)
- 실제 인쇄 출력 검증

**전반**: 정량 지표 부재 (QC 폐기) → **시각적 검증 + 사용자 피드백 의존**
- 추후 정교한 QC 도구 별도 디자인 필요

---

## 8. 폐기되는 것들 (완전 목록)

### 모듈
- `saturation.py`
- `ambient_adapt.py` (cast_match로 대체)
- `tone_curve.py` (tone_match로 대체)
- `skin_adapt.py` (skin_beautify로 재설계)
- `finishing.py` (look/glow/grain으로 분리)
- `booth_config.py` (dead module)
- QC 모듈/로직 (모든 ΔE/hue_drift/clipping/edge_noise 측정)

### 개념/파라미터
- skin_damping (Stage 1에서)
- BG-conditioned tone curve bias (5-point spline 기반)
- Sky/ground/side 방향성 분해 (ambient)
- Region weights (skin/nonskin/hair sky/ground)
- Zone LUT (정합/스타일 양쪽 정당성 없음)
- Type A/B/C tone curve
- BG/FG chroma 비율 (의상 의존)
- height_to_weights (booth_config)
- bbox 기반 BG 분석

### Backward compatibility
- v1.0/v1.1/v1.2 ambient 스키마 호환
- Legacy preset 자동 변환 (별도 마이그레이션 도구로)

---

## 9. v1.6 release 후 향후 작업

검토 중 발견했지만 v1.6 스코프 외:

**Stage 2 atmospheric** (tone_match Stage 2)
- Aerial perspective: 콘트라스트/채도 압축 + 푸른빛
- 검증 후 추가 결정

**EffectLight 모듈**
- Practical light, rim light 등 국소 광원
- 합성 파이프라인 일부 또는 Post-processing

**Skin Beautify 세부 알고리즘**
- 잡티 제거, 디에이징
- 피부톤 다양성 처리 (chroma clamp 동적)
- 별도 모델 도입 검토

**WB 추정 강화**
- Memory color (segmentation 기반)
- ML 기반 WB 추정

**더 정교한 QC 도구**
- 합성 품질 측정 (현재 폐기된 ΔE/hue_drift 대체)
- 사용자 피드백 기반 학습

**해상도 의존성 제거**
- Magic number 정규화 (edge processing)
- 4K/1080p 호환

**Distance field 기반 fall-off**
- erode/dilate 기반 hard edge 개선
- VFX 표준 SDF

---

## 10. 요약

**v1.6 = 합성 파이프라인 재설계.**

- 11개 모듈 → 핵심 합성 4개 (colorspace, bg_analysis, tone_match, cast_match, edge_processing) + Post-processing 4개 (skin_beautify, look, glow, grain)
- 합성 파이프라인 2 Stage로 단순화 (Match → Compositing)
- 모든 의도적 변형은 Post-processing으로 통일
- Pipeline 책임 명확화 (정합 vs 표현 분리)
- VFX 표준 워크플로우 (Wright, premul, Nuke 호환)
- 측정 인프라 단일 출처 (BgColorAnalysis)
- Magic number/임의값 검증 후 확정
- QC는 폐기, 시각적 검증 + 향후 별도 도구

작업 순서: 측정 인프라 → Stage 1 → Premul/Stage 2 → 폐기 → Post-processing → 오케스트레이터 → dev_server.
