# SmartFeed AI

**Personalised news feed ranking, built end to end:** from exploratory notebooks to a
learning-to-rank model, served by a FastAPI service on AWS, with a live interactive dashboard.

Trained on [MIND](https://msnews.github.io), Microsoft's public dataset of real news-feed
impressions and clicks (50,000 users in the small version).

> Status: **Phase 4 of 9 complete**: data pipeline, leak-free features, a LightGBM LambdaRank
> model that beats every baseline on the held-out day, SHAP explanations, and a FastAPI ranking
> service whose features are tested to match training exactly.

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
pip install -e ".[notebook,api,dev]"
```

**Get the data.** MIND is hosted on Hugging Face as a gated dataset. Sign in at
[huggingface.co](https://huggingface.co), accept the terms on
[yjw1029/MIND](https://huggingface.co/datasets/yjw1029/MIND), download `MINDsmall_train.zip` and
`MINDsmall_dev.zip`, put them in `data/raw/`, then:

```bash
python -m smartfeed.data.download --from-zip data/raw/MINDsmall_train.zip data/raw/MINDsmall_dev.zip
python -m smartfeed.data.mind          # parse to Parquet in data/processed/
jupyter lab notebooks/01_eda.ipynb     # on macOS you can also double-click start-jupyter.command

python -m smartfeed.features.build             # leak-free features (~1 min)
python -m smartfeed.models.ranker --phase 2     # baselines + LambdaRank (~5 min)
python -m smartfeed.models.ranker --phase 3     # feature-group selection on 2 days (~35 min)

pip install -e ".[api]"
uvicorn smartfeed.serving.api:app --port 8000   # then open http://localhost:8000/docs
```

Entity embeddings (`entity_embedding.vec`) come inside the MIND zips and are picked up
automatically.

On macOS, if `import lightgbm` fails with a `libomp` error, run `brew install libomp`.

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
│   ├── config.py              # paths and dataset locations
│   ├── data/                  # download, parse MIND → Parquet, synthetic sample
│   ├── features/build.py      # leak-free features (earlier hours only) + serving state
│   ├── evaluation/metrics.py  # AUC, MRR, nDCG@k per impression (MIND protocol)
│   ├── models/
│   │   ├── ranker.py          # baselines, LambdaRank, two-day feature selection, tuning
│   │   └── explain.py         # SHAP contributions and plain-English reasons
│   └── serving/
│       ├── online.py          # features for one request, same formulas as training
│       ├── service.py         # model + live state + metrics
│       └── api.py             # FastAPI app
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features_and_ranking.ipynb
│   └── 03_better_features_tuning_explanations.ipynb
├── reports/                   # metrics, ablation and SHAP summaries (JSON)
├── tests/                     # parsing, metrics vs MIND reference, leakage, serving parity, API
├── .github/workflows/ci.yml   # lint, tests, end-to-end pipeline, notebooks, API smoke test
├── pyproject.toml
└── Makefile
```

## Roadmap

| # | Phase | Status |
|---|---|---|
| 1 | Project setup, data pipeline, EDA | ✅ |
| 2 | Leak-free features, baselines, LightGBM LambdaRank | ✅ |
| 3 | Entity + trending features, two-day validation, tuning, SHAP explanations | ✅ |
| 4 | FastAPI ranking service with live popularity and explanations | ✅ |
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

## Results (Phase 2)

Trained on Nov 9-14 (early stopping on Nov 14), evaluated on **Nov 15, the MIND-small dev day**:
73,152 impressions the model never saw. Metrics are averaged per impression, as on the MIND
leaderboard.

| Ranker | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| Random | 0.5008 | 0.2189 | 0.2239 | 0.2868 |
| Most recent | 0.5141 | 0.2143 | 0.2287 | 0.2915 |
| Most popular (last 24 h) | 0.5683 | 0.2645 | 0.2855 | 0.3467 |
| Text similarity to history | 0.5451 | 0.2484 | 0.2582 | 0.3234 |
| Topic affinity | 0.6195 | 0.2892 | 0.3157 | 0.3766 |
| Highest CTR (last 24 h), best baseline | 0.6444 | 0.3033 | 0.3310 | 0.3943 |
| **LightGBM LambdaRank** (26 features, 191 trees) | **0.6992** | **0.3491** | **0.3848** | **0.4472** |

- **+13.4% nDCG@10** over the best baseline, and AUC 0.70 against 0.64.
- The model relies most on **subcategory, smoothed CTR and the user's subcategory affinity**.
- **Cold-start users** (no click history) are the weak spot: AUC 0.63, against 0.70 for users
  with history. That is the target for Phase 3.
- The logged list position predicts clicks but is **excluded**, because it encodes Microsoft's
  production ranker.

The MIND leaderboard uses the MIND-large test set and large neural models, so its numbers are
not directly comparable with these.

## Phase 3: what didn't work, and what I learned

Two new feature groups were tried: **trending topics** (24 h click rates of a category and
subcategory) and **entities** (people, places and organisations in the headline, with MIND's
pretrained 100-d knowledge-graph embeddings).

1. **First attempt:** all seven new features plus a random search over eight settings, scored on
   Nov 14. It won on Nov 14 (nDCG@10 0.4254 vs 0.4218) but lost on the dev day.
2. **Stricter check:** each feature group was tested on **two** validation days (Nov 13 and Nov 14,
   each model fit on the days before). Entities helped on both days; trending topics helped on one
   and hurt on the other, so they were dropped. Tuning gains (~0.002) were within day-to-day noise.
3. **Result on the dev day, looked at once:** the selected 29-feature model scores nDCG@10 0.4442
   and AUC 0.6954, still slightly below Phase 2. A paired bootstrap over the 73,152 dev
   impressions puts the difference at **−0.0031 nDCG@10 (95% CI −0.0041 to −0.0020)**.

**Decision: the API serves the Phase 2 model.** Its dev score was measured once, before any
Phase 3 work, so it is still an honest estimate. Gains of a few thousandths on earlier days did
not survive one day of drift. Notebook 03 has the full story, including SHAP explanations of the
served model, whose strongest signals are the article's click rate so far, its sub-topic, and
whether the user reads that topic.

## Phase 4: the ranking API

```bash
uvicorn smartfeed.serving.api:app --port 8000
```

| endpoint | what it does |
|---|---|
| `POST /rank` | ranks candidate articles for a user; `explain=true` adds the top 3 SHAP reasons per article |
| `POST /events` | reports shown/clicked outcomes; popularity features update live |
| `GET /articles/{id}` | article details and live popularity |
| `GET /health`, `/model`, `/metrics` | status, model details and dev metrics, latency percentiles |

```bash
curl -X POST localhost:8000/rank -H 'Content-Type: application/json' -d '{
  "user_id": "U46210", "candidates": ["N55689", "N35729", "N33632"], "explain": true }'
```

New articles (for example live headlines) can be ranked by sending their title and category;
users without a stored history can send one, or get cold-start ranking.

- **No training/serving skew:** a test replays logged impressions in time order through the API's
  feature code and requires every one of the 33 features to equal the training value; on real
  dev feeds the API's scores equal the offline model's to 5 decimal places.
- **Speed:** loads in about 2 s; median 14 ms and p95 32 ms per ranking request with
  explanations (measured on a 2-core cloud machine).

