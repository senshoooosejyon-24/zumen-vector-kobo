#!/bin/bash
set -e
cd "$(dirname "$0")"
echo "Checking for updates..."
if curl -fsSL --max-time 20 -o update.zip https://codeload.github.com/senshoooosejyon-24/zumen-vector-kobo/zip/refs/heads/main; then
  rm -rf update_tmp && mkdir update_tmp && unzip -qo update.zip -d update_tmp && cp -R update_tmp/zumen-vector-kobo-main/app/. app/ && cp -R update_tmp/zumen-vector-kobo-main/demo_drawings/. demo_drawings/ && echo "Updated to latest version."
  rm -rf update_tmp update.zip
else
  echo "Update check skipped (offline?)."
fi
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
.venv/bin/python -c "import flask,cv2,reportlab,fitz,rapidocr,PIL" 2>/dev/null || .venv/bin/python -m pip install -q -r app/requirements.txt
cd app
../.venv/bin/python server.py
