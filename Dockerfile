# The full app (FastAPI + Streamlit) in one image; docker-compose.yml runs both.
# The image carries a search index over the 14,335-report sample in the repo, so it works
# with no download. See the README to run it on the full dataset.
FROM python:3.12-slim

RUN useradd -m -u 1000 app && mkdir /app && chown app /app
USER app
ENV PATH=/home/app/.local/bin:$PATH PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU build of torch: the default Linux wheel brings several GB of GPU libraries.
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=app pyproject.toml README.md ./
COPY --chown=app src ./src
RUN pip install --user -e ".[app]"

COPY --chown=app . .
# Also stores both search models in the image, so it starts without internet access.
RUN python -m maude_signal.search.sample_index --data-dir data/sample \
    && python -c "from maude_signal.search.engine import load_reranker; load_reranker()"
ENV HF_HUB_OFFLINE=1 MAUDE_DATA_DIR=data/sample

EXPOSE 8000 8501
CMD ["uvicorn", "maude_signal.api:app", "--host", "0.0.0.0", "--port", "8000"]
