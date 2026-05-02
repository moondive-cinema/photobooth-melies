"""server.py — BG anchor labeling app FastAPI 진입점.

두 가지 실행 모드:

1) 통합 모드 (사용자 라벨링용, 단일 명령):
   $ cd tools/label_app/frontend && npm run build   # 한 번만
   $ uv run python tools/label_app/server.py
   브라우저: http://localhost:5556

2) 개발 모드 (hot-reload):
   터미널 1: uv run python tools/label_app/server.py
   터미널 2: cd tools/label_app/frontend && npm run dev
   브라우저: http://localhost:8080
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 직접 실행 시 프로젝트 루트를 sys.path에 추가. pytest는 pyproject.toml의
# pythonpath로 처리됨.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from tools.label_app.routers import router


_FRONTEND_DIST = _PROJECT_ROOT / "tools" / "label_app" / "frontend" / "dist"


def create_app() -> FastAPI:
    app = FastAPI(title="BG Anchor Labeler", version="1.6.0")

    # Vite dev server (port 8080)는 다른 origin → CORS 허용
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # API는 /api prefix. 정적 파일과 충돌 없게.
    app.include_router(router, prefix="/api")

    # 빌드된 frontend가 있으면 / 에서 서빙 (통합 모드)
    if _FRONTEND_DIST.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(_FRONTEND_DIST), html=True),
            name="frontend",
        )

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="BG Anchor Labeler backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5556)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    has_dist = _FRONTEND_DIST.is_dir()
    msg_lines = ["", f"  BG Anchor Labeler  @  http://{args.host}:{args.port}", ""]
    if has_dist:
        msg_lines += [
            "  ✓ frontend bundled — open in browser:",
            f"      http://localhost:{args.port}",
        ]
    else:
        msg_lines += [
            "  ⚠ frontend not built — choose one:",
            "      통합 모드: cd tools/label_app/frontend && npm run build",
            "      개발 모드: cd tools/label_app/frontend && npm run dev   (포트 8080)",
        ]
    msg_lines += [""]
    print("\n".join(msg_lines), flush=True)

    uvicorn.run(
        "tools.label_app.server:app" if args.reload else app,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
