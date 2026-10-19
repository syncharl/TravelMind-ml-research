FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir uv==0.12.15
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
COPY configs ./configs
COPY scripts ./scripts
ENV HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
EXPOSE 8000
CMD [".venv/bin/uvicorn", "travelmind_ml.service:app", "--host", "0.0.0.0", "--port", "8000"]
