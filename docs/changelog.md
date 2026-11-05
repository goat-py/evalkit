# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-XX-XX

### Added

- `evalkit run` command comparing a baseline and a candidate retriever from a YAML config.
- Metrics: hit rate@k, MRR@k, faithfulness (LLM-as-judge) and latency p50/p95.
- Retriever adapters for Chroma, FAISS and Python callables.
- Judges for OpenRouter and Ollama, plus a mock judge for tests.
- Token-bucket rate limiting (RPM), daily limit (RPD) and retries that honor `Retry-After`.
- Terminal, HTML and JSON reports, each listing the three worst cases per metric.
- Exit codes 0-4 mapped to specific error classes.
- Demo corpus, question set, two example configs and a Docker Compose demo that needs no API key.
- MkDocs Material documentation with an API reference.

### Changed

- Nothing yet; this is the first release.

### Fixed

- Nothing yet; this is the first release.
