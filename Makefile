UV ?= uv
CONFIG ?= configs/experiment.yaml
SERIES ?= reference
RUN ?= reference

.PHONY: build test smoke prepare-data experiment analyze verify aa reproduce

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

analyze:
	$(UV) run analyze --config $(CONFIG) --series $(RUN)

verify:
	$(UV) run verify --config $(CONFIG) --series $(RUN)

aa:
	$(UV) run run-experiment --config $(CONFIG) --series aa_a --datasets credit-g --models LR --strategies B1 --pause-seconds 0
	$(UV) run run-experiment --config $(CONFIG) --series aa_b --datasets credit-g --models LR --strategies B1 --pause-seconds 0
	$(UV) run analyze --config $(CONFIG) --aa aa_a aa_b

warmup:
	$(UV) run run-experiment --config $(CONFIG) --series warmup --seeds 100

reproduce: build prepare-data smoke warmup aa
	$(UV) run run-experiment --config $(CONFIG) --series reference
	$(UV) run analyze --config $(CONFIG) --series reference
	$(UV) run verify --config $(CONFIG) --series reference
