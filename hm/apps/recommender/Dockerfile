# Build context is hm/ (the folder holding docker-compose.yml), so this
# image takes `apps/shared` and `apps/recommender/recsys` with the `hm` extra (torch, numpy, lightgbm) -- the
# same code the scripts and tests use, not a copy.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app

# CPU-only torch first: the default PyPI linux wheel bundles CUDA runtimes and
# is several GB larger than this service needs.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
# Third-party dependencies only (empty package stubs): editing code does not reinstall them.
RUN mkdir -p apps/shared apps/jobs apps/rag/chatbot apps/recommender/recsys \n    && touch apps/shared/__init__.py apps/jobs/__init__.py apps/rag/chatbot/__init__.py apps/recommender/recsys/__init__.py \n    && pip install --no-cache-dir ".[hm]" && pip uninstall -y datn-hm && rm -rf apps build *.egg-info

COPY apps/recommender/requirements.txt ./recommender-requirements.txt
RUN pip install --no-cache-dir -r recommender-requirements.txt

COPY apps/shared ./shared
COPY apps/recommender/recsys ./recsys
COPY apps/recommender/app ./app

EXPOSE 8100
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8100"]
