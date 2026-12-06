#!/bin/bash
set -e
mkdir -p data outputs/figures
python src/build_dataset.py --marcap_dir ../marcap/data --start 2016 --end 2026
python src/eda.py
python src/train_models.py
python src/figures.py
python src/story_figure.py
python src/covid_figure.py
python src/why_vol_figure.py
python src/vol_explain_figure.py
python src/slide_figures.py
python src/report_figures.py
python src/closing_figure.py
