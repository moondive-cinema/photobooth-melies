# BG Anchor Labeling App (v1.6)

운영자가 BG 이미지를 보고 디퓨즈 white/black 영역을 클릭으로 지정 → JSON 출력.
런타임에서 `bg_anchor_resolver`가 이 JSON을 읽어 `tone_match` v4 / `cast_match` v2의 anchor 입력으로 사용.

**Spec**: [`docs/bg_anchor_labeling_app_spec.md`](../../docs/bg_anchor_labeling_app_spec.md)
**Design**: [`docs/bg_anchor_labeling_app_design_guidelines.md`](../../docs/bg_anchor_labeling_app_design_guidelines.md)

---

## 실행 방법

### 의존성 설치 (최초 1회)

```bash
# Backend (FastAPI)
uv sync --extra dev

# Frontend (Vite + React)
cd tools/label_app/frontend && npm install
```

### 통합 모드 (라벨링 사용 — 단일 명령) ⭐ 추천

```bash
# 1) 한 번만 빌드
cd tools/label_app/frontend && npm run build && cd -

# 2) 단일 서버 실행
uv run python tools/label_app/server.py
```

브라우저: **http://localhost:5556**

backend가 빌드된 frontend (`dist/`)를 정적 서빙. UI + API 동일 origin → CORS / 프록시 신경 X.

### 개발 모드 (hot-reload — UI 코드 수정 시)

두 개 터미널 필요:

```bash
# 터미널 1
uv run python tools/label_app/server.py

# 터미널 2
cd tools/label_app/frontend && npm run dev
```

브라우저: **http://localhost:8080** (Vite dev server). `/api/*`는 5556으로 자동 프록시.

---

## 워크플로

1. **첫 실행**: 상단 `📁 BG FOLDER` 버튼 → 모달에서 BG 폴더 navigate
   - 예: `/Users/.../data/bg_candidates`
   - localStorage에 저장됨 (다음 실행 시 자동 복원)

2. **BG 선택**: 상단 dropdown에서 BG 선택. ⚪ 미라벨 / 🟡 부분 / 🟢 완료

3. **Anchor 라벨링**:
   - 좌측 패널의 `WHITE ANCHOR` / `BLACK ANCHOR` / `MID-GRAY` 섹션 중 하나 활성화 (또는 W/B/M 키)
   - **MODE = Circle**: 캔버스 클릭 → patch 추가 (현재 radius 사용)
   - **MODE = Box**: 캔버스 drag → 직사각 patch
   - 같은 디퓨즈 표면에서 여러 patch 추가 권장 (cross-patch 일관성)

4. **검증 확인** (좌측 AGGREGATE):
   - `L`: in bounds 여부 (white 0.55~0.95, black 0.05~0.40)
   - `C` / `C_max`: 무채색 여부 (white only, < 0.05)
   - `L_std`: 패치들이 같은 면인지 (< 0.05)
   - ✓ ok / ⚠ warn — warn 있어도 저장 가능 (override)

5. **다른 BG로 이동**: dropdown 또는 ←/→ 키. dirty 시 confirm.

6. **저장**: `↓ SAVE` 버튼 또는 `Ctrl+S`
   - validation warning 있으면 modal 확인
   - 저장 위치: BG 이미지와 같은 폴더, sibling JSON (`alpine_lake.jpg` → `alpine_lake.json`)
   - 토스트로 결과 표시

7. **검증** (선택): 라벨링 효과 확인
   ```bash
   uv run python tools/preview_phase2.py --bg-preset-dir data/bg_candidates --run-name v4_labeled
   ```

---

## 키보드 단축키

| 키 | 동작 |
|---|---|
| `W` / `B` / `M` | Active anchor 전환 (White / Black / Mid-Gray) |
| `C` / `X` | Mode 전환 (Circle / Box) |
| `[` / `]` | Patch radius -5 / +5 px |
| `H` | 전체 patch overlay 토글 |
| `F` | Fit to view (zoom 1.0, pan 0) |
| `Ctrl+S` (mac: `Cmd+S`) | Save |
| `Delete` / `Backspace` | 선택된 patch 삭제 |
| `Esc` | 선택 해제 |
| `←` / `→` | 이전/다음 BG (dirty 시 confirm) |
| `Alt + drag` 또는 `Space hold + drag` | Pan |
| `Wheel scroll` | Zoom (cursor 중심) |
| `Right-click on patch` | 즉시 삭제 |

---

## JSON 출력 스키마 (v1.6.0)

`source`/`confidence`/`predicted_at`/`verified_at`은 v1.7 DL 검수 호환 필드.
v1.6에서는 `source="manual"`, 나머지 `null` 또는 ISO timestamp.

```json
{
  "schema_version": "1.6.0",
  "bg_id": "alpine_lake",
  "bg_path": "/abs/path/data/bg_candidates/alpine_lake.jpg",
  "anchors": {
    "white": {
      "patches": [
        {"type": "circle", "x": 1234, "y": 567, "r": 30},
        {"type": "box", "x": 2400, "y": 1100, "w": 200, "h": 150}
      ],
      "L": 0.847,
      "C": 0.012,
      "a": -0.003,
      "b": 0.011,
      "L_std_across_patches": 0.018,
      "source": "manual",
      "confidence": null,
      "predicted_at": null,
      "verified_at": "2026-05-02T10:00:00Z"
    },
    "black": { /* same shape */ },
    "mid_gray": null
  },
  "context": null,
  "composition": null
}
```

`mid_gray`는 v1.6 알고리즘이 무시 (선택적 데이터 슬롯). 향후 키커브 분석 / density 모드에서 활용 예정.

---

## 폴더 구조

```
tools/label_app/
├── server.py              # FastAPI 진입점 (uvicorn)
├── routers.py             # API endpoints (/health, /list_bgs, /measure_patches, /save_preset, ...)
└── frontend/
    ├── package.json
    ├── vite.config.js     # port 8080, /api proxy → 5556
    ├── index.html
    └── src/
        ├── main.jsx
        ├── App.jsx        # Top-level state + orchestration
        ├── index.css
        ├── components/
        │   ├── Toolbar.jsx
        │   ├── LeftPanel.jsx     # 3 anchor sections (foldable, white/black default open)
        │   ├── Canvas.jsx        # Image + zoom/pan + patch overlay + clipping/sat masks
        │   ├── RightPanel.jsx    # Zoom + Pixel info + Histogram + JSON preview
        │   ├── Histogram.jsx     # 256-bin SVG bar chart
        │   └── ui.jsx            # Tip/Sec/Sld/Btn/MBtn/IconBtn/Toggle/Modal primitives
        └── utils/
            ├── colorUtils.js     # sRGB → Oklab (matches colorspace.py)
            ├── api.js            # fetch wrapper
            ├── constants.js      # palette + shortcuts
            └── validation.js     # spec §4.2 inline validation rules
```

---

## 트러블슈팅

**프록시 실패 (frontend가 backend에 못 닿음)**
- backend 서버가 5556에서 실행 중인지 확인: `curl http://localhost:5556/health`
- vite.config.js의 BACKEND 변수 확인

**이미지 로드 실패**
- BG 경로가 절대 경로여야 함 (browse 모달이 자동 처리)
- 지원 확장자: `.jpg`, `.jpeg`, `.png`, `.webp`, `.tif`, `.tiff`

**Patch 추가가 안 됨**
- BG가 로드됐는지 확인 (캔버스에 이미지 보임)
- Active anchor가 활성화됐는지 확인 (좌측 섹션 강조)
- 캔버스 영역 *안*을 클릭해야 함 (이미지 밖은 무시)

**측정값이 안 갱신됨**
- 80ms 디바운스 후 `/measure_patches` 자동 호출. 네트워크 지연이 길면 1초 정도 대기
- backend 로그 확인 (`uv run python tools/label_app/server.py`)

---

## 향후 작업 (참고)

- **v1.7**: DL 자동 예측 + 운영자 검수 워크플로 (별도 spec). 현 JSON 스키마 그대로 사용.
- **검증 단계**: 9 BG 라벨링 후 preview_phase2로 라벨 vs fallback 비교
- **Phase 3**: 진짜 합성 (light wrap, edge processing, color bleeding)

---

**테스트**:
- Backend (133 pytest): `uv run pytest validation/`
- Frontend build: `cd tools/label_app/frontend && npm run build`
