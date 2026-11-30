.PHONY: install data sample process features train serve live dashboard demo docker-up docker-down test lint format eda

install:
	pip install -e ".[notebook,api,live,dashboard,dev]"

data:            ## download MIND-small and convert to Parquet
	python -m smartfeed.data.download
	python -m smartfeed.data.mind

sample:          ## synthetic MIND-format data for quick experiments
	python -m smartfeed.data.sample
	python -m smartfeed.data.mind --sample

features:        ## build leak-free ranking features
	python -m smartfeed.features.build

train:           ## Phase 3 model: new features + tuning, report in reports/
	python -m smartfeed.models.ranker --phase 3

serve:           ## ranking API on http://localhost:8000 (docs at /docs)
	uvicorn smartfeed.serving.api:app --port 8000

live:            ## topic classifier for Bluesky posts + MIND replay file
	python -m smartfeed.live.classifier
	python -m smartfeed.live.replay --build

dashboard:       ## Streamlit dashboard (needs the API running)
	streamlit run dashboard/app.py

demo:            ## API + dashboard together
	./start-demo.command

docker-up:       ## API + dashboard in Docker (http://localhost:8501)
	docker compose up --build -d

docker-down:
	docker compose down

test:
	pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

eda:
	jupyter lab notebooks/01_eda.ipynb
