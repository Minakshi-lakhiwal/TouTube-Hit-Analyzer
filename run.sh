#!/usr/bin/env bash
# From PowerShell:  wsl -d Ubuntu-24.04 bash run.sh <setup|collect|track|process|dashboard|test>
set -euo pipefail
cd "$(dirname "$0")"
VENV="$HOME/.venvs/youtube-analytics"
PY="$VENV/bin/python"
case "${1:-}" in
  setup)     python3 -m venv "$VENV"; "$PY" -m pip install -q -r requirements.txt
             MODEL="$HOME/.cache/youtube-analytics/sentiment"; mkdir -p "$MODEL"
             HUB="https://huggingface.co/onnx-community/twitter-xlm-roberta-base-sentiment-ONNX/resolve/main"
             for f in config.json tokenizer.json; do curl -fsSL -o "$MODEL/$f" "$HUB/$f"; done
             [ -s "$MODEL/model.onnx" ] || curl -fL -o "$MODEL/model.onnx" "$HUB/onnx/model_int8.onnx"
             echo "Setup complete." ;;
  collect)   "$PY" pipeline/collect.py; "$PY" pipeline/comments.py ;;
  track)     "$PY" pipeline/track.py ;;
  process)   "$PY" pipeline/sentiment.py; "$PY" pipeline/process.py ;;
  dashboard) "$PY" -m streamlit run dashboard/app.py --server.headless true ;;
  test)      export DATA_DIR=data_test
             "$PY" tests/make_test_data.py; "$PY" pipeline/sentiment.py; "$PY" pipeline/process.py; "$PY" tests/check_app.py ;;
  *)         echo "Usage: run.sh setup|collect|track|process|dashboard|test"; exit 1 ;;
esac
