#!/bin/bash
set -euo pipefail

PYTHON="python3"
if [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
fi

"$PYTHON" -m pip install -r requirements.txt
"$PYTHON" -m uvicorn api:app --reload --host 0.0.0.0 --port 8000
