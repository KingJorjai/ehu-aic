# EHU-AIC

Team repository for the *Artificial Intelligence in Cybersecurity* course
(Faculty of Computer Science, UPV/EHU).

## Project I - Phase I: network-attack detection on CIC-UNSW-NB15

Two models trained on a 403,124-flow subset of CIC UNSW-NB15 (76 numeric
features, 10 classes): a **simple decision tree** and a **complex balanced
random forest**, with a multilayer perceptron as a course reference. The main
metric is macro-F1 because 80% of the traffic is benign.

## Layout of `CIC-UNSW-DatasetProjectIPhaseI/`

- `docs/` - course material provided by the professors.
- `edu/` - team study notebooks (Spanish) that explain the pipeline step by step.
- `src/` - `preprocess.py`, `train.py`, `predict.py`, `evaluate.py`.
- `models/` - saved joblib pipelines (`*_full.pkl` are refit on all data).
- `reports/` - LaTeX report and Beamer slides, figures and `metrics*.json`.
  Datasets: `CIC-UNSW-DataProjectIPhaseI.csv` and
  `CIC-UNSW-LabelsProjectIPhaseI.csv`.

## Setup

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Commands (run inside `CIC-UNSW-DatasetProjectIPhaseI/`)

```sh
python src/train.py --preset m   # 15k cross-validation screening (metrics.json)
python src/train.py --preset h   # honest deduplicated holdout (metrics_holdout.json)
python src/train.py --preset l   # refit on all data (metrics_full.json + *_full.pkl)
python src/predict.py --model models/rf_full.pkl --input in.csv --output pred.csv
cd reports && pdflatex report.tex && pdflatex report.tex   # report
cd reports && pdflatex slides.tex && pdflatex slides.tex   # slides
```
