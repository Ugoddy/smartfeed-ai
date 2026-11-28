#!/bin/zsh
# Double-click to start the SmartFeed ranking API and open its interactive docs in Chrome.
cd ~/Documents/smartfeed-ai || exit 1
source .venv/bin/activate
python -c "import fastapi, uvicorn" 2>/dev/null || pip install -q -e ".[api]"
# first run only: build the model's feature data (about a minute)
[ -f models/feature_artifacts_mind_small.joblib ] || python -m smartfeed.features.build
(sleep 4 && open -a "Google Chrome" http://localhost:8000/docs) &
uvicorn smartfeed.serving.api:app --port 8000
