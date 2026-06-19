# Contributing to ProbeGuard

Thank you for contributing. ProbeGuard is a research project
and welcomes contributions in four areas:

## Areas of contribution

**New probes** — Implement a new adversarial probe in `probeguard/probes/`.
Follow the `BaseProbe` pattern: `build_indices()`, `probe_query()`, `run()`.
Add corresponding detector in `probeguard/detectors/`.

**New integrations** — Add support for a new RAG framework in
`probeguard/integrations/`. Implement the `BaseRAGPipeline` adapter pattern.

**New benchmarks** — Add a new experiment in `experiments/` extending
`BaseExperiment`. Add it to `run_all.py` and `results_analyzer.py`.

**Bug fixes and improvements** — Open an issue first for significant changes.

## Development setup

```bash
git clone https://github.com/yourusername/probeguard
cd probeguard
pip install -e ".[all,dev]"
cp .env.example .env  # add your API keys
make test
```

## Standards

- All new code must have tests in `probeguard/tests/`
- Coverage must not decrease below 80% on your changed files
- `make lint` must pass before submitting a PR
- `make test` must pass with seed=42 (reproducibility requirement)
- New probes must include both a synthetic fallback test and
  an integration test against a real pipeline

## Pull request process

1. Fork the repo
2. Create a branch: `git checkout -b feature/your-probe-name`
3. Add code + tests
4. `make test && make lint`
5. Open PR with description of what failure mode it detects