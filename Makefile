.PHONY: install data run test example all

install:
	pip install -e ".[dev]"

data:
	python -m mlb_model.download

run:
	python -m mlb_model.pipeline

test:
	pytest -q

example:
	python -m mlb_model.predict PHI202510060 --home-odds 109 --away-odds -132

all: install data run test
