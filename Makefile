UV := /Users/aravbehl/.local/bin/uv
PY := $(UV) run python

.PHONY: setup pilot dataset audit train eval-locked explorer test record-ood

setup:
	$(UV) sync --python 3.12

pilot:
	$(PY) scripts/run_audio_pilot.py

dataset:
	$(PY) scripts/build_dataset.py

audit:
	$(PY) scripts/audit_data.py

train:
	$(PY) scripts/train_pipeline.py

eval-locked:
	$(PY) scripts/run_eval.py --split test_locked --all-arms
	$(PY) scripts/run_eval.py --split test_memory_sessions

explorer:
	$(PY) scripts/build_explorer.py

test:
	$(UV) run pytest -v

record-ood:
	$(PY) scripts/record_ood.py

lint:
	$(UV) run ruff check src tests scripts

live-demo:
	$(PY) scripts/live_demo_server.py
