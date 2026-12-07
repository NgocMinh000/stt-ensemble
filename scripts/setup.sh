#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v ffmpeg >/dev/null || { echo 'Cần cài: sudo apt-get install ffmpeg'; exit 1; }
python3.12 -m venv .venv
.venv/bin/python -m pip install 'uv==0.13.7'
.venv/bin/uv sync --frozen --python .venv/bin/python
echo 'Đã cài pipeline và web demo. Tải model: .venv/bin/cg-stt download --models-dir models'
