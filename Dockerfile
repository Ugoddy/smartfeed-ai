# SmartFeed AI: one image for the ranking API and the dashboard.
#   docker compose up --build        (see compose.yaml)
# The trained model files in models/ are copied into the image; in the cloud they come from S3.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# 1) dependencies only, so code changes don't reinstall them
COPY pyproject.toml README.md ./
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
deps = p['dependencies'] + [d for k in ('api', 'live', 'dashboard') for d in p['optional-dependencies'][k]]; \
open('/tmp/requirements.txt', 'w').write('\n'.join(deps))" \
    && pip install -r /tmp/requirements.txt

# 2) the code (editable install keeps models/ and reports/ next to it)
COPY src ./src
RUN pip install --no-deps -e . && chown -R app /app
COPY --chown=app dashboard ./dashboard
COPY --chown=app .streamlit ./.streamlit

# 3) the trained model files and reports
COPY --chown=app models ./models
COPY --chown=app reports ./reports

USER app
EXPOSE 8000 8501
CMD ["uvicorn", "smartfeed.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
