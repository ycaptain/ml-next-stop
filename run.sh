#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python test_rules.py -v
python -u train.py
python analysis.py
python diagnostics.py
python controls.py
python followup.py
python paired.py
python figure.py
python verify.py
python -u retune.py
python -u history.py
python check_extra.py
python -u june.py
python compare.py
python check_june.py
python -u forest_grid.py
python -u long_run.py
python route_groups.py
python figures_final.py
python check_extension.py
python -u expanded_test.py
python -u sensitivity.py
python check_validation.py
python decisions.py
