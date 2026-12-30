PY ?= python
PROFILE ?= test
PORT ?= 8765

.PHONY: help install demo serve test lint typecheck bench-asr fixtures clean

help:
	@echo "install    install the package with dev extras (uv)"
	@echo "fixtures   generate synthetic test audio"
	@echo "demo       stream a WAV through a live WebSocket (offline profile by default)"
	@echo "serve      run the API on :8000"
	@echo "test       run the test suite"
	@echo "lint       ruff check + format --check"
	@echo "typecheck  mypy --strict on src"
	@echo "bench-asr  measure RTF for the profile's models"
	@echo "der        score the synthetic fixture with the model-free baseline"
	@echo "diarize    transcribe + diarize a WAV into a transcript document"
	@echo "api-demo   upload → search → retrieve over real HTTP, then clean up"

install:
	uv sync --extra dev

fixtures:
	$(PY) scripts/make_fixtures.py

demo: fixtures
	$(PY) scripts/demo.py --profile $(PROFILE) --port $(PORT) --fast

serve:
	$(PY) -m rt_speech.api.app --profile $(PROFILE) --port 8000

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

typecheck:
	mypy src/rt_speech

bench-asr:
	$(PY) scripts/bench_asr_backend.py --profile $(PROFILE) --audio tests/fixtures/two_speaker_12s.wav --repeats 3

der: fixtures
	$(PY) scripts/eval_der.py --synthetic
	$(PY) scripts/eval_der.py --reference tests/fixtures/two_speaker_12s.rttm \
		--predict-windowed tests/fixtures/two_speaker_12s.wav --collar 0.0 \
		--json artifacts/der_synthetic.json

diarize: fixtures
	$(PY) scripts/diarize_file.py --file tests/fixtures/two_speaker_12s.wav \
		--profile $(PROFILE) --out artifacts/transcript.json --rttm artifacts/hypothesis.rttm

api-demo: fixtures
	$(PY) scripts/demo_api.py --profile test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache artifacts build dist
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
