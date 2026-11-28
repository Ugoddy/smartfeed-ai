.PHONY: install data sample process features train test lint format eda

install:
	pip install -e ".[notebook,dev]"

data:            ## download MIND-small and convert to Parquet
	python -m smartfeed.data.download
	python -m smartfeed.data.mind

sample:          ## synthetic MIND-format data for quick experiments
	python -m smartfeed.data.sample
	python -m smartfeed.data.mind --sample

features:        ## build leak-free ranking features
	python -m smartfeed.features.build

train:           ## baselines + LightGBM LambdaRank, report in reports/
	python -m smartfeed.models.ranker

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
