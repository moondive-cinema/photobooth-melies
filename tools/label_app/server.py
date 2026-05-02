"""server.py — BG anchor labeling app FastAPI 진입점.

실행:
    uv run python tools/label_app/server.py

기본 포트 5556 (preview_phase2의 5555와 분리). Frontend (Vite, port 8080)
에서 호출.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 직접 실행 시 (uv run python tools/label_app/server.py) 프로젝트 루트를
# sys.path에 추가. pytest는 pyproject.toml의 pythonpath로 처리됨.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from tools.label_app.routers import router


def create_app() -> FastAPI:
    app = FastAPI(title="BG Anchor Labeler", version="1.6.0")

    # Vite dev server는 다른 origin → CORS 허용 필요
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="BG Anchor Labeler backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5556)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    print(
        f"BG Anchor Labeler @ http://{args.host}:{args.port}\n"
        f"  Frontend (Vite): http://localhost:8080\n"
        f"  /health, /list_bgs?dir=, /load_image?path=, /measure_patches, /save_preset"
    )

    uvicorn.run(
        "tools.label_app.server:app" if args.reload else app,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
