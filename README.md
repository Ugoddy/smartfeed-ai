# SmartFeed AI

**Personalised news feed ranking, built end to end:** from exploratory notebooks to a
learning-to-rank model, served by a FastAPI service on AWS, with a live interactive dashboard.

Trained on [MIND](https://msnews.github.io), Microsoft's public dataset of real news-feed
impressions and clicks (50,000 users in the small version).

> Status: **Phase 1 of 9 complete** (project setup, data pipeline, exploratory analysis).

---

## Why this problem

Every feed (news, social or video) has to decide, out of thousands of candidates, which few
items to show first. That decision is a ranking problem: the model is judged on whether the
items a user actually engages with appear near the top of *their* feed, not on overall accuracy.

## Architecture (target)

```
MIND impressions ──► notebooks (EDA, features, training) ──► LightGBM LambdaRank model
                                                                   │
                         live feed source ──► FastAPI ranking service (/rank, /health, /metrics)
                                                   │  Docker · GitHub Actions · AWS ECR/ECS
                                                   ▼
                                    Streamlit dashboard (live feed, analytics, model insights)
```

## Quickstart

```bash
git clone <your-repo-url> smartfeed-ai && cd smartfeed-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[notebook,dev]"
```

**Get the data.** MIND is hosted on Hugging Face as a gated dataset. Sign in at
[huggingface.co](https://huggingface.co), accept the terms on
[yjw1029/MIND](https://huggingface.co/datasets/yjw1029/MIND), download `MINDsmall_train.zip` and
`MINDsmall_dev.zip`, put them in `data/raw/`, then:

```bash
python -m smartfeed.data.download --from-zip data/raw/MINDsmall_train.zip data/raw/MINDsmall_dev.zip
python -m smartfeed.data.mind          # parse to Parquet in data/processed/
jupyter lab notebooks/01_eda.ipynb     # on macOS you can also double-click start-jupyter.command
```

No data yet? `python -m smartfeed.data.sample` writes a small **synthetic** dataset in the same
format so the code and tests run. It exists for testing only; don't report results from it.

With `make` installed: `make install`, `make data`, `make test`, `make lint`.

## Data

| table | one row per | key columns |
|---|---|---|
| `news` | article | `news_id`, `category`, `subcategory`, `title`, `abstract` |
| `behaviors` | impression (one feed shown to one user) | `impression_id`, `user_id`, `time`, `history` |
| `interactions` | (impression, candidate article) | `news_id`, `clicked`, `n_candidates` |

`interactions` is the training table for ranking. Evaluation is grouped by `impression_id`.

MIND is released by Microsoft under the
[Microsoft Research License Terms](https://msnews.github.io); the data is not committed
to this repository.

## Project structure

```
smartfeed-ai/
├── src/smartfeed/
│   ├── config.py            # paths and dataset locations
│   └── data/
│       ├── download.py      # fetch + extract MIND (with mirror fallback)
│       ├── mind.py          # parse TSVs → tidy tables → Parquet
│       └── sample.py        # synthetic MIND-format data for tests/CI
├── notebooks/
│   └── 01_eda.ipynb         # exploratory analysis
├── tests/                   # pytest suite (runs on synthetic data, no download needed)
├── data/                    # raw/ and processed/ (git-ignored)
├── .github/workflows/ci.yml # lint + tests on every push
├── pyproject.toml
└── Makefile
```

## Roadmap

| # | Phase | Status |
|---|---|---|
| 1 | Project setup, data pipeline, EDA | ✅ |
| 2 | Feature engineering (leak-free, time-aware) | ⏳ |
| 3 | Baselines + LightGBM LambdaRank, evaluated with NDCG@5/10, MRR, AUC | ⏳ |
| 4 | FastAPI ranking service | ⏳ |
| 5 | Live feed layer + Streamlit dashboard | ⏳ |
| 6 | Docker + Docker Compose | ⏳ |
| 7 | CI/CD with GitHub Actions (AWS via OIDC, no stored keys) | ⏳ |
| 8 | AWS deployment (ECR, ECS Fargate, S3, CloudWatch) with cost controls | ⏳ |
| 9 | Monitoring, documentation, demo | ⏳ |

## Phase 1 findings (MIND-small)

From `notebooks/01_eda.ipynb`, 156,965 training impressions and 5.8M candidate rows:

- **It is a ranking problem.** A feed holds a median of 24 candidate articles and gets 1 click;
  overall click-through rate is 4.0%.
- **History predicts clicks.** Candidates in a category that makes up 50%+ of a user's reading
  history are clicked 2.1x as often as categories the user never reads.
- **Popularity is extremely concentrated.** The top 1% of articles take 52% of all clicks.
- **News is perishable.** An article stays in feeds for a median of about 6 hours, and 46% of
  dev-day articles never appeared in training, so content features matter more than article IDs.
- **Users are known by their history, not their ID.** 88% of dev-day users have no training
  impressions, but only 3% have an empty click history.

## Results

Model results will be added after Phase 3. Every number reported will come from the MIND dev
split, compared against random, most-popular and most-recent baselines.
