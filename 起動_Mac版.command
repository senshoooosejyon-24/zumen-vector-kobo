#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
.venv/bin/python -c "import flask,cv2,reportlab,fitz,rapidocr,PIL" 2>/dev/null || .venv/bin/python -m pip install -q -r app/requirements.txt
cd app
../.venv/bin/python server.py
