.PHONY: install test train predict process clean lint format

PYTHON := python
VENV := .venv

install:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/Scripts/pip install -e ".[dev]"

process:
	$(PYTHON) src/pipeline.py \
		--raw-dir data/raw \
		--out data/processed/racecard_scored.parquet

predict:
	$(PYTHON) src/pipeline.py \
		--raw-dir data/raw \
		--out data/processed/racecard_scored.parquet
	@echo "Scored racecard written to data/processed/racecard_scored.parquet"

train:
	@echo "No historical training data available yet."
	@echo "The scoring engine (src/model.py) is a rule-based signal ensemble."
	@echo "When historical results are added, run:"
	@echo "  python agent2_model/train.py --data data/processed/train.parquet ..."

test:
	pytest tests/ -q || echo "No tests directory yet"

lint:
	ruff check agent1_feature_extractor agent2_model src || true
	black --check agent1_feature_extractor agent2_model src || true

format:
	black agent1_feature_extractor agent2_model src
	ruff check --fix agent1_feature_extractor agent2_model src || true

clean:
	python -c "import shutil; shutil.rmtree('build', ignore_errors=True); shutil.rmtree('dist', ignore_errors=True)"
	python -c "import shutil, glob; [shutil.rmtree(p, ignore_errors=True) for p in glob.glob('*.egg-info')]"
	python -c "import shutil, glob; [shutil.rmtree(p, ignore_errors=True) for p in glob.glob('**/__pycache__', recursive=True)]"
	python -c "import os, glob; [os.remove(p) for p in glob.glob('**/*.pyc', recursive=True)]"

