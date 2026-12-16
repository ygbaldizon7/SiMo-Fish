PYTHON ?= python
.PHONY: reproduce test dataset check
reproduce:
	$(PYTHON) scripts/reproduce.py
check:
	$(PYTHON) scripts/check_assets.py
test:
	$(PYTHON) -m unittest discover -s tests -v
dataset:
	$(PYTHON) scripts/prepare_dataset.py --output runs/dataset
