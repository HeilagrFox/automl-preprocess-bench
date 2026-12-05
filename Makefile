UV ?= uv
CONFIG ?= configs/experiment.yaml
SERIES ?= reference

.PHONY: build test smoke prepare-data experiment

build:
	$(UV) sync --frozen

test:
	$(UV) run pytest -q

smoke: test prepare-data
	$(UV) run run-experiment --config $(CONFIG) --series smoke --datasets diabetes --seeds 101 --pause-seconds 0

prepare-data:
	$(UV) run prepare-data --config $(CONFIG)

experiment:
	$(UV) run run-experiment --config $(CONFIG) --series $(SERIES)
