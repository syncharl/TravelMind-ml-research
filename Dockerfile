FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir uv==0.12.15
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
COPY configs ./configs
COPY scripts ./scripts
COPY experiments/moscow_v3/protocol.json experiments/moscow_v3/model_files.json experiments/moscow_v3/concepts.json experiments/moscow_v3/taxonomy.json ./experiments/moscow_v3/
COPY experiments/moscow_v3/data/places.csv experiments/moscow_v3/data/profiles.csv experiments/moscow_v3/data/rankings.json experiments/moscow_v3/data/expansions.json ./experiments/moscow_v3/data/
ENV HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
EXPOSE 8000
CMD [".venv/bin/uvicorn", "travelmind_ml.service:app", "--host", "0.0.0.0", "--port", "8000"]
