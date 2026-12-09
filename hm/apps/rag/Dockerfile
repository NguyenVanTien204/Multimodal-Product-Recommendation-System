# Build context is hm/ (the folder holding docker-compose.yml), so the image takes `apps/shared` and
# `apps/rag/chatbot`: the same code the scripts and tests use, not a copy.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/hf_cache TOKENIZERS_PARALLELISM=false PYTHONPATH=/app

# CPU-only torch/torchvision first: the default PyPI Linux wheels bundle CUDA runtimes (GBs).
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
# Third-party dependencies only (empty package stubs): editing code does not reinstall them.
RUN mkdir -p apps/shared apps/jobs apps/rag/chatbot apps/recommender/recsys \n    && touch apps/shared/__init__.py apps/jobs/__init__.py apps/rag/chatbot/__init__.py apps/recommender/recsys/__init__.py \n    && pip install --no-cache-dir ".[rag]" && pip uninstall -y datn-hm && rm -rf apps build *.egg-info

COPY apps/rag/requirements.txt ./rag-requirements.txt
RUN pip install --no-cache-dir -r rag-requirements.txt

COPY apps/shared ./shared
COPY apps/rag/chatbot ./chatbot
COPY apps/rag/app ./app

EXPOSE 8200
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8200"]
