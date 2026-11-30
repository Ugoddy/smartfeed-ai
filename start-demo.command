#!/bin/zsh
# Double-click to start SmartFeed AI: the ranking API (with the live Bluesky stream) and the
# dashboard, which opens in Chrome. Close this window (or press Ctrl+C) to stop both.
cd ~/Documents/smartfeed-ai || exit 1
source .venv/bin/activate
python -c "import fastapi, uvicorn, websockets, streamlit, plotly, better_profanity" 2>/dev/null \
  || { echo "First run: installing the dashboard libraries (a few minutes)..."; pip install -e ".[api,live,dashboard]"; }
# first run only: build anything missing
[ -f models/feature_artifacts_mind_small.joblib ] || python -m smartfeed.features.build
[ -f models/topic_classifier_mind_small.joblib ] || python -m smartfeed.live.classifier
[ -f models/replay_mind_small.parquet ] || python -m smartfeed.live.replay --build
pkill -f "uvicorn smartfeed.serving.api" 2>/dev/null   # an API left running earlier
uvicorn smartfeed.serving.api:app --port 8000 &
API_PID=$!
trap "kill $API_PID 2>/dev/null" EXIT INT TERM
echo "Loading the model (about 30 seconds)..."
until curl -sf localhost:8000/health >/dev/null; do sleep 2; done
(sleep 4 && open -a "Google Chrome" http://localhost:8501) &
streamlit run dashboard/app.py --server.port 8501
