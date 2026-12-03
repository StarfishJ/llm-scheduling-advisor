#!/bin/zsh
# Start the three services on this machine, from the project root:  zsh app/run_all.sh
# predictor :8001 (Yuchen Huang), scheduler :8002 (Wenxuan Yang), front end :8501 (Yifan Tian). Ctrl+C stops all three.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
# optional API keys for the live check (ANTHROPIC_API_KEY=..., OPENAI_API_KEY=..., one per line). Keep this file private: never share or commit it.
[ -f app/.env ] && { set -a; source app/.env; set +a; }
$PY app/predictor/server.py & P1=$!
$PY app/scheduler/server.py & P2=$!
trap "kill $P1 $P2 2>/dev/null" EXIT INT TERM
until curl -sf localhost:8001/api/health >/dev/null; do sleep 1; done
until curl -sf localhost:8002/api/health >/dev/null; do sleep 1; done   # the scheduler is healthy once it can reach the predictor
echo "predictor: http://localhost:8001/api/ui/   scheduler: http://localhost:8002/api/ui/   app: http://localhost:8501"
# only this machine can open the app (the live check runs LLMs here and can use API keys); to share it on a network on purpose,
# replace 127.0.0.1 with 0.0.0.0
.venv/bin/streamlit run app/frontend/app.py --server.port 8501 --server.headless true --server.address 127.0.0.1
