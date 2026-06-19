FROM python:3.10-slim

LABEL maintainer="aimtoaiengineer12@gmail.com"
LABEL description="ProbeGuard: Adversarial RAG Pipeline Evaluation"

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY pyproject.toml .
COPY probeguard/ probeguard/
COPY experiments/ experiments/
COPY cli.py .
COPY README.md .

RUN pip install --no-cache-dir -e ".[all]"

# NLTK data
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# Non-root user for security
RUN useradd -m probeguard && chown -R probeguard /app
USER probeguard

# Default: run demo
CMD ["probeguard", "--help"]