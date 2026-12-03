# EHU-AIC

Team repository for the *Artificial Intelligence in Cybersecurity* course
(Faculty of Computer Science, UPV/EHU).

## Course material

- `docs/sessions/` - official Cyber-track slides, sessions 1–8 (theory and
  practical), indexed in `docs/sessions/README.md`.
- `docs/notebooks/` - AI-track notebooks on adversarial examples and on
  reinforcement learning.
- `notes/` - exam notes as a Quarto site (study material, Spanish), published at
  <https://kingjorjai.github.io/ehu-aic/>.

## Publishing the notes site

The site lives in `notes/` and is published to GitHub Pages from the `gh-pages`
branch of the public mirror (`KingJorjai/ehu-aic`):

```sh
git remote add github https://github.com/KingJorjai/ehu-aic.git   # once
git push github main
bash notes/publish.sh
```

`notes/publish.sh` renders with Quarto (`QUARTO_BIN`, default `quarto`), copies
the output into a worktree of `gh-pages` and pushes it. It refuses to run with
uncommitted changes, so what is online always matches a commit. To preview
locally: `cd notes && quarto preview`.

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

## Project I - Phase II: detection on traffic generated with `gen_traffic`

Phase II builds the dataset instead of using a public one: we generate 36 pcaps
with the lab generator, extract and label flows with the **session-5 tool**
(`--labels --t-start`), and train a binary and a multi-class
detector. Main results: binary tree 0.777 macro-F1 in grouped 5-fold CV
(MLP 0.491; 0.983 on a deduplicated holdout and 0.975 on a random 70/15/15
split), multi-class tree 0.443 (the cascade does not beat it: 0.416 under grouped
folds), binary MLP 0.975 under a plausible parameter shift.

The 18,540 flows contain only 2,384 distinct feature vectors, because the
generator emits single-packet events; keep that in mind when reading the
cross-validation numbers.

### Layout of `CIC-UNSW-DatasetProjectIPhaseII/`

- `src/` - `gen_phase2.sh` (pcaps), `make_dataset.py` (CSV), `train2.py`,
  `predict2.py`, and the experiment scripts (`autoencoder.py`, `cascade.py`,
  `shift_benchmark.py`, `train_robust.py`, `compare_phases.py`, `per_class.py`,
  `representativeness.py`, `ae_bottleneck.py`, `labeller_check.py`,
  `phase1_importance.py`, `feature_selection.py`, `model_feature_sweep.py`,
  `nontabular_feature_sweep.py`, `train_final.py`, `operating_point.py`,
  `nested_threshold.py`, `nested_selection.py`, `merge_classes.py`,
  `rules_baseline.py`, ...).
- `data/` - generated pcaps and flows (git-ignored). `reports/manifest.csv` is
  the tracked copy of the sweep manifest.
- `models/` - `p2_binary_*`, `p2_multi_*` and `*_robust.pkl` pipelines.
- `reports/` - LaTeX report, Beamer slides, figures and `metrics_*.json`.
- root - `phase2_flows_{bin,multi}.csv`, `features.txt`,
  `features_final.txt`, `features_robust.txt`.

The scripts expect `bocata-de-jamon/` (the team repo with the C tools) next to
`ehu-aic/`; override the location with `BOCATA_DIR` and the scratch directory
with `AIC_TMP`. `src/toolchain.py` builds the extractor in a scratch copy, so
`bocata-de-jamon/` is never rebuilt in place.

### Commands (run inside `CIC-UNSW-DatasetProjectIPhaseII/`, venv active)

```sh
bash run_all.sh                  # full pipeline, or step by step:
bash src/gen_phase2.sh           # pcaps + labelled flows in data/
python src/make_dataset.py       # phase2_flows_{bin,multi}.csv
python src/train2.py --task binary
python src/train2.py --task multi
python src/predict2.py --model models/p2_binary_mlp.pkl --input in.csv --output pred.csv
python src/diagnose.py binary    # contradictory labels, importance, timing
python src/kfold_sweep.py        # k = 2,3,5,10 and repeated grouped CV
python src/representativeness.py # KS against the session 3/5 references
python src/labeller_check.py     # labeller vs session-5 office-day labels
python src/phase1_importance.py --sample 3000 --repeats 3
                                 # Phase I tree/RF/MLP permutation importance
python src/feature_selection.py --cv 5 --seeds 0 1 2 3 4
                                 # Phase I prior -> Phase II subset ablation
python src/model_feature_sweep.py --cv 5 --seeds 0 1 2
                                 # tree/RF/MLP on every feature subset
python src/nontabular_feature_sweep.py --sections all --epochs-ae 150 --epochs-seq 8 --folds-seq 3
                                 # cascade/AE/robust/CNN/GRU/LSTM sweep
python src/operating_point.py    # 0.5 vs threshold chosen for 5% FAR
python src/nested_threshold.py   # nested grouped threshold
python src/merge_classes.py      # synflood + synflooddist ablation
python src/train_final.py        # experimental 8-feature models
python src/rules_baseline.py     # session-5 rule alerts on other groups
python src/nested_selection.py   # nested grouped selection of k
cd reports && pdflatex report_phase2.tex && pdflatex report_phase2.tex
cd reports && pdflatex slides_phase2.tex && pdflatex slides_phase2.tex
```
