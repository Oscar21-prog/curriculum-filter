FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Create non-root user for runtime safety
RUN useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml LICENSE README.md ./
COPY src ./src

# Install runtime dependencies (CPU PyTorch wheel keeps image compact)
RUN pip install --upgrade pip \
    && pip install --extra-index-url https://download.pytorch.org/whl/cpu .

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "cvmatch.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
