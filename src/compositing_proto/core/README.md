# AI Virtual Photo Booth — Compositing Pipeline

**프로젝트 멜리에스 서브프로젝트**  
Magic Hour Inc. | compositing_proto v1.5 | 2026-04

---

## 1. 설계 철학

| 원칙 | 내용 |
|------|------|
| **AI where necessary** | Diffusion 모델은 촬영 시점 파이프라인에서 사용하지 않는다 |
| **피지컬 조명이 shape, 포스트가 tone** | 조명이 90%, 포스트는 10% 미세 조정 |
| **배경을 조명에 맞추는 역발상** | 배경이 AI 생성이므로 조명 셋업에 맞는 배경을 만든다 |
| **사전 계산 최대화** | offline에서 계산, runtime은 lookup만. 30초 예산이 핵심 제약 |
| **scalar → structured** | 단일 전역값보다 방향성·구간·부위별로 분해하되 연산 비용은 유지 |
| **보호가 아닌 적응** | 피부를 변화에서 격리하는 대신 환경에 맞게 다르게 적응시킨다 |

### 색공간 사용 원칙

```
Oklab      : Layer 1-3.5 (밝기·채도·색상 보정)   → 지각 균일, hue 선형성
Linear RGB : Layer 4 (합성·light wrap)             → 물리적 빛 계산
sRGB       : 입출력 인터페이스                      → 카메라·디스플레이 표준
```

---

## 2. 아키텍처

```
┌─────────────────────────────────────────────┐
│  오프라인 (배경 생산 시)                       │
│                                               │
│  Background Image                             │
│      ↓ bg_analyzer.py                         │
│  BG Chroma / L Stats / Sky/Ground Tint        │
│      ↓ + VLM 분석                             │
│  Preset JSON (배경별 1회 생성)                 │
│                                               │
│  booth_config.py → y-to-height LUT (1회)      │
└─────────────────────────────────────────────┘
                    ↓ 촬영 시
┌─────────────────────────────────────────────┐
│  런타임 (30초 이내)                           │
│                                               │
│  FG + Alpha + Skin Mask                       │
│  BG + Preset JSON + BoothConfig               │
│      ↓ compositor.py                          │
│                                               │
│  [L1   ] tone_curve.py     → Oklab L          │
│  [L2   ] saturation.py     → Oklab C          │
│  [L3   ] ambient_adapt.py  → Oklab a,b (방향성)│
│  [L3.5 ] skin_adapt.py     → L guidance + C   │
│  [L4   ] edge_processing.py                    │
│          → edge extend → composite             │
│          → bleed → directional wrap             │
│          → edge blur (Linear RGB)               │
│  [Post ] finishing.py                           │
│          → Zone LUT (on composite FG)           │
│          → Luminance-dependent Grain            │
│      ↓                                        │
│  Result sRGB + QC Report                      │
└─────────────────────────────────────────────┘
```

---

## 3. 모듈 구성 (10 core modules)

| 모듈 | 역할 | 색공간 |
|------|------|--------|
| `colorspace.py` | sRGB ↔ Linear ↔ Oklab 변환 | — |
| `booth_config.py` | 카메라 모델 + y픽셀→실제높이 LUT | — |
| `bg_analyzer.py` | 배경 이미지 분석 → 프리셋 파라미터 | Oklab |
| `tone_curve.py` | L1: 5-point LUT + BG-conditioned bias | Oklab L |
| `saturation.py` | L2: zone scale + BG-conditioned chroma | Oklab C |
| `ambient_adapt.py` | L3: 방향성 환경광 sky/ground/side | Oklab a,b |
| `skin_adapt.py` | L3.5: L guidance + C clamp | Oklab |
| `edge_processing.py` | L4: edge extend + composite + bleed + directional wrap + edge blur | Linear RGB |
| `finishing.py` | Post: Zone LUT + Luminance-dependent Grain | Oklab / sRGB |
| `compositor.py` | 파이프라인 오케스트레이터 + QC | — |

---

## 4. 프로세싱 파이프라인

### Layer 순서 및 핵심 공식

```
[L1] Tone Curve (Oklab L)
  LUT = CubicSpline(anchors + bg_shadow_lift + bg_highlight_rolloff) [4096-entry float]
  L_corrected = interp(L, lut_x, lut_y)
  L_final = L + (L_corrected - L) × (1 - skin_mask × skin_damping)

[L2] Saturation (Oklab C = sqrt(a²+b²))
  scale = Σ zone_weight × zone_scale × BG_conditioned_ratio
  a, b *= scale   ← hue 완전 보존

[L3] Ambient Adaptation (Oklab a, b)
  w_sky, w_ground = height_LUT → smoothstep weights
  region_sky = 1 + skin_mask×(0.70-1) + hair_mask×(1.20-1)
  delta_a = sky.a × lum×w_sky×region_sky × alpha_gate × skin_gate
          + ground.a × lum×w_ground×region_ground × ...
          + [side terms if enabled]

[L3.5] Skin Adaptation (Oklab)
  delta_L = (L_target - L) × L_influence × skin_mask × alpha
  C_target = clip(C, C_min, C_max) × clamp_strength + C × (1-clamp_strength)
  a, b *= C_target / C   ← hue 보존

[L4] Edge Extend + Light Wrap (Linear RGB)
  # Step 0: Edge extend — 반투명 엣지의 FG RGB를 안쪽 불투명 색으로 확장
  fg_solid = fg × (alpha > 0.9)
  fg_extended = GaussianBlur(fg_solid) / GaussianBlur(solid_mask)
  fg_clean = lerp(fg_extended, fg, clamp(alpha/0.9))

  # Step 1: Alpha composite
  composite = fg_clean × α + bg × (1-α)

  # Step 2: Color bleeding (optional)
  bleed_band = clip(α - erode(α), 0, 1)
  bg_soft = GaussianBlur(bg, sigma=bleed_radius×3)   # dominant color 수렴
  composite += (bg_soft - composite) × bleed_band × bleed_intensity

  # Step 3: Directional light wrap
  bg_blur = GaussianBlur(bg)
  if light_direction: bg_blur = warpAffine(bg_blur, shift)   # 광원 방향 shift
  wrap_band  = clip(dilate(α) - α, 0, 1)
  chroma_attn = FG 내부 경계의 chroma 기반 (v1.5: 외부→내부 참조 수정)
  wrap = bg_blur × wrap_band × intensity × chroma_attn
  composite += wrap × (1 - screen_ratio × composite)

  # Step 4: Edge blur
  edge_w = inner + outer
  composite = composite × (1-edge_w) + blurred × edge_w

[Post] Finishing
  Zone LUT: composite FG 영역을 Oklab 변환 → zone LUT → sRGB 복원
  Grain: zone별 noise_sigma = std(BG_residual[zone]) × strength
         sigma_map = Σ zone_w × zone_sigma   (luminance-dependent)
         result += normal(0,1) × sigma_map × alpha_mask
```

---

## 5. Preset JSON 스키마 (v1.5)

```json
{
  "background_id": "string",
  "context": {
    "environment": "outdoor_forest",
    "time_of_day": "golden_hour",
    "dominant_light_direction": "backlit",
    "dominant_light_ct": 3200,
    "ambient_description": "string (VLM 출력)",
    "contrast_character": "high | medium | low",
    "lateral_light": false,
    "schema_version": "1.5"
  },
  "skin_damping": 0.4,

  "tone_curve": {
    "type": "A | B | C",
    "anchors": [[0,8],[64,50],[128,115],[192,190],[255,248]],
    "contrast_preserve": 0.7,
    "bg_ev_offset": 0.015,
    "bg_shadow_lift": 0.08,
    "bg_highlight_rolloff": 0.0,
    "bg_influence": 0.6
  },

  "saturation": {
    "shadow_scale": 0.65, "midtone_scale": 0.85, "highlight_scale": 1.0,
    "skin_protection": 0.6,
    "bg_shadow_scale": 1.0, "bg_midtone_scale": 1.0, "bg_highlight_scale": 1.0,
    "bg_influence": 0.0,
    "_bg_chroma_shadow": 0.08, "_bg_chroma_midtone": 0.15, "_bg_chroma_highlight": 0.22
  },

  "ambient_adaptation": {
    "sky":    {"a": -0.012, "b": -0.018},
    "ground": {"a":  0.025, "b":  0.038},
    "side_L": null, "side_R": null,
    "strength_shadow": 0.75, "strength_midtone": 0.25, "strength_highlight": 0.0,
    "region": {
      "skin_sky": 0.70, "nonskin_sky": 1.00, "hair_sky": 1.20,
      "skin_ground": 0.45, "nonskin_ground": 1.00, "hair_ground": 0.60
    }
  },

  "skin_adapt": {
    "L_target": 0.50, "L_influence": 0.12,
    "C_min": 0.06, "C_max": 0.18,
    "C_clamp_strength": 0.50, "influence": 0.70
  },

  "light_wrap": {
    "width_px": 8, "intensity": 0.3, "edge_blur_px": 0.8,
    "screen_ratio": 0.65, "chroma_damp": 0.40,
    "light_direction": null,
    "bleed_intensity": 0.0, "bleed_radius_px": 4, "bleed_skin_damp": 0.6
  },

  "finishing": {
    "grain_enabled": false, "grain_strength": 0.6,
    "grain_fg_only": true, "grain_luminance_only": true,
    "zone_lut_enabled": false,
    "shadow_anchors": null, "highlight_anchors": null,
    "zone_lut_influence": 0.8
  }
}
```

### skin_adapt.L_target 자동 연결 지침 (v1.5)

배경 프리셋 생성 파이프라인에서 `bg_analyzer.L_mean` 값을 `skin_adapt.L_target`에 자동 기입:

```python
bg_result = analyze_background(bg_srgb)
preset["skin_adapt"]["L_target"] = bg_result.L_mean
```

---

## 6. 파라미터 가이드

### 배경마다 조정

| 파라미터 | 안전 범위 | 역할 |
|---------|---------|------|
| `sky.a`, `sky.b` | ±0.05 | 상단 환경광 색조 |
| `ground.a`, `ground.b` | ±0.05 | 하단 환경광 색조 |
| `strength_shadow` | 0.3~0.9 | 섀도우 틴트 강도 |
| `light_wrap.intensity` | 0.15~0.4 | wrap 번짐 강도 |
| `light_wrap.light_direction` | null 또는 (dx,dy) | 광원 방향성 wrap shift |
| `tone_curve.anchors` | — | 명암 룩 |

### 배경 카테고리마다 조정

| 파라미터 | 주의사항 |
|---------|---------|
| `skin_damping` | 0.4~0.75. 낮추면 더 물들지만 hue drift 위험 |
| `skin_adapt.L_influence` | **0.25 이상 금지**. 기본 0.08~0.15 |
| `bg_influence` (tone/sat) | 0.4~0.8. 배경 문맥 반영 강도 |
| `light_wrap.screen_ratio` | 0.5~0.8. 밝은 배경일수록 높게 |
| `bleed_intensity` | 0.0~0.3. 강한 단색 배경에서만 |

### 거의 고정

| 파라미터 | 기본값 | 변경 시점 |
|---------|-------|---------|
| `skin_adapt.C_min/max` | 0.06/0.18 | 특수 조명 이외 불필요 |
| `light_wrap.chroma_damp` | 0.40 | 고채도 의상 많으면 높임 |
| `ambient.region.*` | 0.45~1.20 | 부위별 ambient 수용 비율 |

---

## 7. 추후 튜닝 항목

### Phase 0 완료 후 즉시

**BG-conditioned saturation 활성화**  
현재 `saturation.bg_influence: 0.0`. FG chroma 측정값 확보 후:

```python
fg_ref = compute_fg_chroma_reference(fg_srgb, alpha, skin_mask)
scales = bg_result.saturation_scales(**fg_ref)
# preset에 scales 저장 + bg_influence: 0.5~0.7 설정
```

### Phase 1 이후

- `height_to_weights` smoothstep 파라미터: 실사용자 테스트로 조정
- Zone LUT (`finishing.zone_lut_enabled`): 배경 카테고리별 shadow/highlight 커브 라이브러리 구축
- BG-conditioned tone curve type 자동 선택: `contrast_character` → `type` 매핑
- Hair mask 별도 세그멘테이션: MediaPipe Face Mesh hair segment 등으로 정확한 hair mask 제공

### 구조적 개선 (비용 큰 것)

**3-1 Edge gradient wrap** (보류)  
`|∇alpha|` 기반 wrap localization. BiRefNet-HR 통합 이후 활성화 예정.  
현재 matte 품질에서는 gradient가 노이즈를 증폭함.  
단, `|∇alpha|`의 low-frequency component만 사용하면 노이즈 증폭 없이 적용 가능할 수 있음.

**Premultiplied alpha 전환** (보류)  
현재 straight alpha 기반. Edge blur 시 dark halo 가능성 있음.  
파이프라인 전체 구조 변경 수반하므로 Phase 1 이후 검토.

**AI-only 전환 가능성**  
반년마다 벤치마크: 플랫 조명 촬영본 → AI 리라이팅 → 인쇄 품질 비교.  
현재 `LightWrapPreset` 교체로 전환 가능한 구조 유지 중.

---

## 8. 실행 방법

```bash
# 단위 테스트
python -m pytest validation/ -v   # 66 tests

# 합성 이미지로 파이프라인 검증
PYTHONPATH=. python run_validation.py pipeline \
    --synthetic \
    --preset data/presets/forest_golden_hour_01.json \
    --output ./output --debug

# 실제 이미지
PYTHONPATH=. python run_validation.py pipeline \
    --fg portrait.png --bg background.png --mask alpha.png \
    --preset data/presets/forest_golden_hour_01.json \
    --output ./output --debug

# Python API
from compositing_proto.core.compositor import CompositingPipeline
pipeline = CompositingPipeline.from_preset_file('data/presets/forest_golden_hour_01.json')
result, qc, _ = pipeline.run(fg_srgb, bg_srgb, alpha, skin_mask)
```

---

## 9. QC 기준

| 지표 | 한계값 | 비고 |
|------|--------|------|
| Skin ΔE (Oklab 유클리드) | < 5.0 | v1.5: 최종 result 기준 측정 |
| Skin Hue drift | < 5.0° | v1.5: 최종 result 기준 측정 |
| 클리핑 비율 | < 0.1% | |
| Alpha edge noise | < 0.15 | v1.5 추가: 경고만 (pass/fail 비영향) |

---

## 10. 알려진 한계

| 항목 | 내용 |
|------|------|
| **Global ambient만 지원** | Local color bleed, mixed lighting, 위치별 광원 분리 불가 |
| **바닥 기하 없는 그림자** | 현재 2D 투영. 미디엄와이드 이하 샷이므로 발 미노출 전제 |
| **matte 품질 의존** | BiRefNet-HR 통합 전까지 머리카락 엣지 거칠 수 있음. v1.5 matte QC로 모니터링 |
| **CPU 성능** | 4K numpy 약 2~3초. 프로덕션은 PyTorch CUDA (10~30× 빠름) |
| **Straight alpha** | Premultiplied 전환 전까지 어두운 BG + 밝은 FG 경계에서 subtle dark halo 가능 |

---

## 11. 버그 수정 이력

| 버그 | 증상 | 수정 |
|------|------|------|
| CubicSpline `clamped` | identity curve S자 왜곡 (ΔL=0.013) | `not-a-knot` 교체 |
| 정수 LUT 양자화 | identity ΔL=0.002 초과 | 4096-entry float + np.interp |
| float64 행렬 | 4K 라운드트립 4096ms | _M1/_M2 float32 |
| ambient alpha 미게이팅 | 블랙배경 전체에 shadow zone 틴트 | `× alpha` 추가 |
| light wrap 순서 | edge blur가 wrap 외곽 미처리 | composite→wrap→edge blur |
| edge blur zone | alpha=0 외부라 wrap 경계 블러 안됨 | dilated alpha 기반 확장 |
| **bg_linear 미정의** (v1.5) | L4에서 NameError | `srgb_to_linear(bg)` 추가 |
| **Zone LUT dead code** (v1.5) | fg_oklab 수정이 result에 미반영 | composite FG에 직접 적용으로 변경 |
| **QC 측정 대상** (v1.5) | L3.5까지만 측정, L4+finishing 누락 | 최종 result Oklab 역변환 후 측정 |
| **chroma_proxy 참조** (v1.5) | wrap band에서 fg_linear(그레이BG) 참조 | FG 내부 경계 chroma로 수정 |
| **skin_protection 부호 반전** (v1.5) | skin 채도 변화가 보호 대신 증폭됨 | 마이너스 부호 제거 |
| **_fast_cbrt LMS 클리핑** (v1.5) | linear RGB >1.0 시 Oklab 변환 오차 (ΔL≈0.008) | >1.0 np.cbrt 폴백 + 상한 클리핑 제거 |

---

## 12. v1.5 변경 요약

| 변경 | 파일 | 카테고리 |
|------|------|----------|
| bg_linear 누락 수정 | compositor.py | Bug fix |
| Zone LUT composite FG 적용 | compositor.py | Bug fix |
| QC 최종 result 기준 측정 | compositor.py | Bug fix |
| Matte QC (alpha_edge_noise) 추가 | compositor.py | 신규 |
| Edge extend (spill decontamination) | edge_processing.py | 신규 |
| Chroma proxy FG 내부 참조로 수정 | edge_processing.py | Bug fix |
| Directional light wrap | edge_processing.py | 신규 |
| Bleed sigma 증가 (dominant color) | edge_processing.py | 개선 |
| Luminance-dependent grain | finishing.py | 개선 |
| skin_protection 부호 반전 수정 | saturation.py | Bug fix |
| _fast_cbrt LMS>1.0 폴백 | colorspace.py | Bug fix |
