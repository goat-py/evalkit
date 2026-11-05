# syntax=docker/dockerfile:1

# ---- Build stage: install the package and its dependencies into /install ----
FROM python:3.10-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --prefix=/install .

# ---- Runtime stage ----
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/cache/fastembed

COPY --from=builder /install /usr/local

WORKDIR /app
COPY examples ./examples

RUN useradd --create-home --uid 1000 evalkit \
    && mkdir -p /cache/fastembed \
    && chown -R evalkit:evalkit /app /cache
USER evalkit

ENTRYPOINT ["evalkit"]
CMD ["--help"]
