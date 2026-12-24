PYTHON ?= python
# macOS system make strips inherited DYLD_* variables. Use the OpenMP
# runtime shipped by the pinned scikit-learn wheel when Homebrew lacks one.
ifeq ($(shell uname -s),Darwin)
OMP_DIR := $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_path('purelib') + '/sklearn/.dylibs')")
ifneq ($(wildcard $(OMP_DIR)/libomp.dylib),)
PYTHON := DYLD_FALLBACK_LIBRARY_PATH="$(OMP_DIR)" $(PYTHON)
endif
endif
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
.PHONY: sample collect enrich features analyze backtest verify app reproduce
sample:
	$(PYTHON) -m src.data_collection --sample
collect: sample
	$(PYTHON) -m src.data_collection
	$(PYTHON) -m src.calendar_data
enrich:
	$(PYTHON) -m src.sessions
features:
	$(PYTHON) -m src.preprocessing
	$(PYTHON) -m src.feature_engineering
analyze: features
	$(PYTHON) -m src.eda
	$(PYTHON) -m src.reliability
backtest: analyze
	$(PYTHON) -m src.backtest
	$(PYTHON) -m src.diagnostics
	$(PYTHON) -m src.explainability
verify:
	$(PYTHON) -m ruff check src tests app.py
	$(PYTHON) -m pytest -q
reproduce: backtest
	$(MAKE) verify
app:
	$(PYTHON) -m streamlit run app.py
