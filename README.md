# SmartFeed AI

**Personalised news feed ranking, built end to end:** from exploratory notebooks to a
learning-to-rank model, served by a FastAPI service on AWS, with a live interactive dashboard.

Trained on [MIND](https://msnews.github.io), Microsoft's public dataset of real news-feed
impressions and clicks (50,000 users in the small version).

**Live demo:** [dashboard](http://13.49.130.47) · [API docs](http://13.49.130.47:8000/docs)
(it may be switched off between demos to save cost).

![SmartFeed dashboard ranking live Bluesky posts](docs/images/live-feed.png)

| | |
|---|---|
| **Result** | On a full held-out day of real traffic (73,152 feeds), the model reaches nDCG@10 **0.447** vs **0.347** for "most popular": **+29%**, AUC 0.699 vs 0.568 |
| **Serving** | FastAPI, about 70 ms to rank and explain a feed; online features tested to match training exactly |
| **Live** | Ranks the public Bluesky firehose in real time: ~3,500 posts/min scanned, filtered for language, spam and profanity |
| **Engineering** | 49 tests, CI on every push, Docker, keyless CI/CD to AWS (OIDC), EC2 with continuous deployment, alarms and hourly uptime checks |

---

## Why this problem

Every feed (news, social or video) has to decide, out of thousands of candidates, which few
items to show first. That decision is a ranking problem: the model is judged on whether the
items a user actually engages with appear near the top of *their* feed, not on overall accuracy.

## Architecture

```mermaid
flowchart LR
  subgraph Offline
    MIND[MIND impressions<br/>and clicks] --> NB[Notebooks:<br/>EDA, features] --> TRAIN[LightGBM<br/>LambdaRank]
  end
  subgraph AWS[AWS, Stockholm]
    S3[(S3: model files)] --> IMG
    IMG[ECR: Docker image] --> EC2
    subgraph EC2[EC2 t3.small, Elastic IP]
      API[FastAPI ranking API<br/>+ live features] --- DASH[Streamlit dashboard]
    end
    CW[CloudWatch alarms] -.-> EC2
  end
  TRAIN --> S3
  BSKY[Bluesky Jetstream<br/>posts + likes] --> API
  GH[GitHub Actions:<br/>CI, build, deploy, uptime] -- OIDC --> IMG
  GH -- Systems Manager --> EC2
  USER((Visitors)) --> DASH
```

## Quickstart

```bash
git clone <your-repo-url> smartfeed-ai && cd smartfeed-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[notebook,api,live,dashboard,dev]"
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

python -m smartfeed.live.classifier             # topic labels for live posts (a few minutes)
python -m smartfeed.live.replay --build         # the dev-day replay file
streamlit run dashboard/app.py                  # with the API running; or start-demo.command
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
│   ├── serving/
│   │   ├── online.py          # features for one request, same formulas as training
│   │   ├── service.py         # model + live state + metrics
│   │   └── api.py             # FastAPI app
│   └── live/
│       ├── bluesky.py         # Jetstream consumer, filters, demo reader personas
│       ├── classifier.py      # TF-IDF topic classifier (MIND categories) for live posts
│       └── replay.py          # replays the MIND dev day through the service, live metrics
├── dashboard/app.py           # Streamlit dashboard (talks only to the API)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features_and_ranking.ipynb
│   └── 03_better_features_tuning_explanations.ipynb
├── reports/                   # metrics, ablation and SHAP summaries (JSON)
├── tests/                     # parsing, metrics vs MIND reference, leakage, serving parity, API
├── Dockerfile, compose.yaml   # one image; API + dashboard services
├── infra/bootstrap.sh         # one-time AWS setup: budget, ECR, model bucket, OIDC role
├── infra/deploy_ec2.sh        # one-time server setup: EC2 + Elastic IP, deploy permissions
├── .github/workflows/ci.yml   # lint, tests, end-to-end pipeline, notebooks, API + Docker smoke tests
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
| 5 | Live feed layer + Streamlit dashboard | ✅ |
| 6 | Docker + Docker Compose | ✅ |
| 7 | CI/CD with GitHub Actions (AWS via OIDC, no stored keys) | ✅ |
| 8 | AWS deployment (ECR, S3, EC2 + Elastic IP, Systems Manager) with cost controls | ✅ |
| 9 | Monitoring, documentation, demo | ✅ |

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

## Phase 5: live feed and dashboard

On macOS, double-click **`start-demo.command`**: it starts the API and opens the dashboard at
http://localhost:8501. The dashboard has three tabs.

**🔴 Live now (Bluesky).** The API reads Bluesky's public
[Jetstream](https://github.com/bluesky-social/jetstream) firehose (no account or key needed).
It keeps original English posts that look like news, labels each with a MIND topic, adds it to
the ranking service as a new article, and counts its likes as clicks. Pick a reader (sports fan,
markets, entertainment, lifestyle, news, or a brand-new visitor) and the model ranks the last
hour of posts for them, with the top reasons for each position.

- Filters, in order: replies, non-English, self-labelled content (e.g. adult), a blocked-word
  list, fewer than 8 words, backfilled posts older than an hour, topic-classifier confidence
  below 0.5, and a profanity check (`better-profanity`, which also catches spellings like
  "sh1t"). The dashboard shows how many posts each filter removed.
- The topic classifier (TF-IDF + logistic regression, trained on 65k MIND articles) gets the
  category right for **76%** of held-out articles (majority class: 31%), and **85%** when it is
  confident (≥ 0.5), which is 79% of articles.
- **This tab is a demo, not a result.** The model learned from MIND news clicks; Bluesky gives
  no impression data, so nothing here can be scored. Other platforms (X, Instagram, TikTok,
  Facebook) don't offer a free public stream, which is why Bluesky is used.

**📈 Model performance (MIND replay).** This is the measured part. Every one of the 73,152 feeds
shown on the MIND dev day (Nov 15, 2019) is replayed in time order: the service ranks the feed
with only what it has seen so far, the real clicks are revealed and scored, and the outcomes are
fed back so popularity features update for later feeds. A *most popular in the last 24 h*
ranking is scored on the same feeds. A test checks that a full replay reproduces the offline
evaluation, so the numbers you watch build up are the real ones. Over the first 4,000 feeds the
model reaches AUC 0.708 against 0.595 for the popularity ranking (nDCG@10 0.489 vs 0.365).

**⚙️ Model & API.** Model details, the offline comparison with every baseline, what the model
relies on, and live API latency.

| endpoint | what it does |
|---|---|
| `GET /live/feed?persona=…` | the latest Bluesky posts ranked for a demo reader |
| `GET /live/stats`, `/live/personas` | stream status, filter counts, topic mix; reader profiles |
| `POST /replay/start`, `/replay/stop` | replay the dev day (`speed` in feeds per second) |
| `GET /replay/status`, `/replay/recent` | live model-vs-baseline metrics; latest feeds and clicks |

`SMARTFEED_BLUESKY=0` turns the stream off. The dashboard only calls the API
(`SMARTFEED_API_URL`), so it can be hosted separately from it.



## Phase 6: Docker

One image holds the code, its dependencies and the trained model files; Docker Compose runs it as
two services, the ranking API and the dashboard.

```bash
docker compose up --build -d      # dashboard: http://localhost:8501 · API docs: http://localhost:8000/docs
docker compose down
```

On macOS, double-click `start-docker.command` (Docker Desktop must be running).

- **Small and safe:** `python:3.12-slim` base, only the files the service needs (`.dockerignore`
  keeps data, notebooks and environments out), and the app runs as a non-root user.
- **Fast rebuilds:** dependencies are installed in their own layer, so changing the code doesn't
  reinstall them.
- **Health-checked:** the dashboard starts only once the API reports healthy, and both restart
  automatically if they stop.
- **Tested in CI:** every push builds the image, starts it with the synthetic sample model, and
  checks `/health` and `/rank`.

The model files are copied into the image for now; in the AWS deployment (Phase 8) they will be
loaded from S3 so the image stays the same across model updates.

## Phase 7: CI/CD to AWS

```
push to main ──► CI (lint, tests, pipeline, notebooks, API + Docker smoke tests)
                   │ passes
                   ▼
                 Build and push: sign in to AWS with OIDC ─► fetch model from S3
                                 ─► build image ─► start it, check /health ─► push to ECR
```

- **No stored keys.** GitHub proves who it is to AWS with a short-lived OIDC token. The IAM
  role trusts only this repository's `main` branch and can only push to one ECR repository and
  read one S3 bucket.
- **The model stays out of git.** MIND's licence doesn't allow redistributing the data, so the
  trained model files live in a private S3 bucket and are fetched at build time.
- **Nothing broken gets pushed.** The image is only built after CI passes, and only pushed after
  the built image has started and answered `/health` with the real model.
- **Cost guard.** A monthly budget emails at 80% of $13 (about £10) and when the forecast goes
  over. ECR keeps only the last 3 images.

One-time setup, in AWS CloudShell: `bash infra/bootstrap.sh you@example.com`, then add the
printed `AWS_REGION`, `AWS_ROLE_ARN` and `MODEL_BUCKET` as GitHub repository variables and
upload the model files to `s3://<bucket>/models/`.

## Phase 8: running on AWS

```
GitHub ──(OIDC)──► ECR image ──► EC2 t3.small (Stockholm, fixed Elastic IP)
                                   ├─ api        :8000  FastAPI + live Bluesky stream
                                   └─ dashboard  :80    Streamlit
```

- **One small server.** A `t3.small` (2 GB) runs the same image as two containers, exactly as
  `docker compose` does locally. A fixed Elastic IP keeps the link stable across restarts.
- **Continuous deployment.** After CI passes and the new image is pushed, the workflow tells the
  server (through AWS Systems Manager, so no SSH keys or open SSH port) to pull it and restart.
  If the server is stopped, the image is still pushed and the next start picks it up.
- **One-click on/off.** *Actions → Server → Run workflow* starts, stops or reports on the server.
  Running costs about $0.025 an hour; stopped, only the disk and address (about $5 a month).
- **Locked down.** Only ports 80 and 8000 are open; the instance role can only pull images and
  talk to Systems Manager; IMDSv2 only; encrypted disk; "standard" CPU credits so a busy day can
  throttle but never surprise-bill.

One-time setup, after Phase 7: `bash infra/deploy_ec2.sh` in AWS CloudShell.

## Phase 9: monitoring and hardening

![Model performance tab: the MIND replay, model vs most popular, hour by hour](docs/images/model-performance.png)

- **Alarms** ([`infra/monitoring.sh`](infra/monitoring.sh)): if AWS hardware fails the server is
  recovered automatically; if it stops responding it is rebooted; low CPU credits send an email.
- **Uptime check** ([`uptime.yml`](.github/workflows/uptime.yml)): every hour, from outside AWS,
  GitHub checks the API, the dashboard and that the Bluesky stream is connected, and emails on
  failure. It skips the check while the server is deliberately stopped.
- **Spam filter:** the first public run ranked a counterfeit-jersey advert first for "Sports fan".
  Posts are now scored on advert phrases ("stitched", "% off", "promo code"...), product-listing
  patterns and links to shop sites (a price alone isn't enough, so news like "oil jumps to $85"
  stays), and each account can have at most 3 posts kept per hour, which stops bots that post
  the same advert in endless variations.
- **Performance:** the server's CPU sat at its 20% baseline with its credits spent. Profiling the
  live stream at realistic rates (50 posts and 800 likes a second) showed two hot spots:

  | Step | Before | After |
  |---|---|---|
  | Profanity check, per post | 76 ms (library compares every word variant) | microseconds (set lookup, same word list) |
  | Topic classifier, per post | 18 ms (scikit-learn copied the 26 MB weights each call) | 0.4 ms (weights laid out once, same probabilities to 1e-7) |
  | Whole live stream | 78% of a CPU core | **12%** of a CPU core |

## What I'd do next

- Retrain on data that allows commercial use (MIND is licensed for non-commercial research only).
- A/B test the ranker against "most popular" on real traffic instead of a replay.
- Add a two-tower or transformer text encoder for cold-start articles, and compare against the
  current TF-IDF/SVD features under the same time-aware protocol.

