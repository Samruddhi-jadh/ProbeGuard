.PHONY: install test lint format clean demo experiments docs docker

# ── Setup ─────────────────────────────────────────────────────────────────────
install:
	pip install -e ".[all,dev]"
	python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

install-base:
	pip install -e "."

# ── Testing ───────────────────────────────────────────────────────────────────
test:
	pytest probeguard/tests/ -v --tb=short

test-fast:
	pytest probeguard/tests/ -v --tb=short \
		-k "not Integration" \
		--ignore=probeguard/tests/test_phase5.py

test-coverage:
	pytest probeguard/tests/ \
		--cov=probeguard \
		--cov-report=term-missing \
		--cov-report=html:reports/coverage \
		-v

test-all-phases:
	pytest probeguard/tests/ -v --tb=short -p no:warnings

# ── Code quality ──────────────────────────────────────────────────────────────
lint:
	ruff check probeguard/ experiments/ cli.py
	mypy probeguard/ --ignore-missing-imports

format:
	black probeguard/ experiments/ cli.py
	ruff check --fix probeguard/ experiments/ cli.py

# ── Demo ──────────────────────────────────────────────────────────────────────
demo:
	@echo "Running ProbeGuard demo..."
	probeguard run \
		--corpus data/demo_corpus.jsonl \
		--queries data/demo_queries.txt \
		--pipeline-id demo_run \
		--output reports/ \
		--no-attribution

demo-diagnose:
	probeguard diagnose \
		--query "What is the indemnification clause?" \
		--corpus data/demo_corpus.jsonl \
		--expected "hold harmless"

# ── Experiments ───────────────────────────────────────────────────────────────
experiments-fast:
	python experiments/run_all.py --fast --results-dir experiments/results

experiments-full:
	python experiments/run_all.py \
		--n-docs 500 \
		--n-queries 100 \
		--results-dir experiments/results

table1:
	python experiments/results_analyzer.py \
		--results-dir experiments/results \
		--output-dir experiments/results

# ── Paper ─────────────────────────────────────────────────────────────────────
paper:
	cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

# ── Docker ───────────────────────────────────────────────────────────────────
docker-build:
	docker build -t probeguard:latest .

docker-run:
	docker-compose up probeguard

docker-experiments:
	docker-compose up experiments

# ── Notebook ──────────────────────────────────────────────────────────────────
notebook:
	cd notebooks && jupyter notebook demo_walkthrough.ipynb

# ── Release ───────────────────────────────────────────────────────────────────
build:
	python -m build

release-check:
	twine check dist/*

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".chroma*" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".probeguard*" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf dist/ build/ *.egg-info/ 2>/dev/null || true
	@echo "Clean complete."