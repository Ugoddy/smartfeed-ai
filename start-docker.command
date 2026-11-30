#!/bin/zsh
# Double-click to run SmartFeed AI in Docker (API + dashboard), then open the dashboard in Chrome.
# Needs Docker Desktop running. Stop it with the Stop button in Docker Desktop or `docker compose down`.
cd ~/Documents/smartfeed-ai || exit 1
if ! docker info >/dev/null 2>&1; then
  echo "Docker Desktop isn't running. Open it, wait for 'Engine running', then try again."
  read -k1; exit 1
fi
for f in models/feature_artifacts_mind_small.joblib models/lambdarank_mind_small_phase2.txt \
         models/topic_classifier_mind_small.joblib models/replay_mind_small.parquet; do
  [ -f "$f" ] || { echo "Missing $f: run start-demo.command once first."; read -k1; exit 1; }
done
# free the ports if the non-Docker demo is still running
pkill -f "uvicorn smartfeed.serving.api" 2>/dev/null
pkill -f "streamlit run dashboard" 2>/dev/null
echo "Building and starting the containers (the first build takes a few minutes)..."
docker compose up --build -d || { read -k1; exit 1; }
echo "Waiting for the model to load..."
until curl -sf localhost:8000/health >/dev/null; do sleep 3; done
until curl -sf localhost:8501 >/dev/null; do sleep 2; done
open -a "Google Chrome" http://localhost:8501
echo "SmartFeed AI is running in Docker: dashboard http://localhost:8501, API http://localhost:8000/docs"
echo "Showing logs (closing this window does not stop the containers)."
docker compose logs -f
