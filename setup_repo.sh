#!/usr/bin/env bash
# setup_repo.sh — 프로젝트 디렉토리 구조 생성 스크립트
#
# 사용법:
#   1. uv init photo-booth-melies && cd photo-booth-melies
#   2. 이 스크립트와 모든 소스 파일을 루트에 복사
#   3. bash setup_repo.sh
#   4. uv sync
#
# 또는 이미 git repo가 있으면 루트에서 바로 실행

set -e

echo "📁 Creating directory structure..."

# 디렉토리 생성
mkdir -p src/compositing_proto/core
mkdir -p matting
mkdir -p tools/static
mkdir -p data/presets
mkdir -p validation
mkdir -p output
mkdir -p docs

# __init__.py
cat > src/compositing_proto/__init__.py << 'EOF'
"""compositing_proto — AI Virtual Photo Booth Compositing Pipeline."""
__version__ = "1.5.0"
EOF

cat > src/compositing_proto/core/__init__.py << 'EOF'
"""Core compositing pipeline modules."""
from .compositor import CompositingPipeline, CompositePreset, QCResult

__all__ = ["CompositingPipeline", "CompositePreset", "QCResult"]
EOF

cat > matting/__init__.py << 'EOF'
"""Matting modules (BiRefNet-HR)."""
EOF

# .gitkeep
touch data/presets/.gitkeep
touch validation/.gitkeep
touch output/.gitkeep

echo ""
echo "📋 Expected file placement:"
echo ""
echo "  파이프라인 코어 (src/compositing_proto/core/):"
echo "    colorspace.py, tone_curve.py, saturation.py,"
echo "    booth_config.py, bg_analyzer.py, ambient_adapt.py,"
echo "    skin_adapt.py, edge_processing.py, finishing.py,"
echo "    compositor.py, README.md"
echo ""
echo "  매팅 (matting/):"
echo "    birefnet_matting.py"
echo ""
echo "  개발 도구 (tools/):"
echo "    comp_dev_server.py"
echo "    static/comp_dev.html"
echo ""
echo "  문서 (docs/):"
echo "    AI_버추얼포토부스_리서치_개발계획안_v1_0.md"
echo "    AI_버추얼포토부스_설계보완안_v1_1.md"
echo "    compositing_review_v1_5.md"
echo ""
echo "  루트:"
echo "    pyproject.toml, .gitignore, README.md"
echo ""
echo "✅ Structure ready. Now:"
echo "   1. Copy files to the locations above"
echo "   2. uv sync"
echo '   3. uv run python -c "from compositing_proto.core import CompositingPipeline; print(\"OK\")"'
