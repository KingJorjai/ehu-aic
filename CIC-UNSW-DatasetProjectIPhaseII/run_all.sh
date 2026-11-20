#!/usr/bin/env bash
# Reproduce the Phase II pipeline.
#   bash run_all.sh          core pipeline (minutes)
#   bash run_all.sh --full   also the slow deep-learning experiments
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

PY="${PYTHON:-python}"
FULL=0
[ "${1:-}" = "--full" ] && FULL=1

step() { printf '\n== %s ==\n' "$1"; }

step "1/8 generate pcaps and labelled flows"
bash src/gen_phase2.sh

step "2/8 build the two dataset CSVs"
"$PY" src/make_dataset.py

step "3/8 train and evaluate both tasks"
"$PY" src/train2.py --task binary
"$PY" src/train2.py --task multi

step "4/8 diagnostics, per-class metrics, feature filter"
"$PY" src/holdout_far.py
"$PY" src/diagnose.py binary
"$PY" src/diagnose.py multi
"$PY" src/per_class.py
"$PY" src/feature_filter.py

step "5/8 learning-rate sweep and extra ablations"
"$PY" src/lr_sweep.py --task both
"$PY" src/extra_ablations.py

step "6/8 robustness: cascade, shift benchmark, robust models"
"$PY" src/cascade.py
"$PY" src/cascade_grouped.py
"$PY" src/shift_benchmark.py
"$PY" src/train_robust.py

step "7/8 representativeness, labeller check, Phase I comparison"
"$PY" src/representativeness.py
"$PY" src/labeller_check.py
"$PY" src/ae_bottleneck.py
"$PY" src/compare_phases.py
"$PY" src/kfold_sweep.py
"$PY" src/cross_group_ext.py
if "$PY" -c 'import json,sys; sys.exit(json.load(open("reports/cross_group.json")).get("kind") != "real")' 2>/dev/null; then
  echo "keeping real cross-group results (reports/cross_group.json)"
else
  "$PY" src/proxy_crossgroup.py
fi

if [ "$FULL" -eq 1 ]; then
  step "8/8 autoencoder, PCA, sequences, drift, feature provenance, figures"
  "$PY" src/autoencoder.py --latent both --epochs 150
  "$PY" src/pca_analysis.py
  "$PY" src/cnn1d.py --task binary --epochs 30
  "$PY" src/cnn1d.py --task multi --epochs 30
  "$PY" src/gru.py --epochs 30
  "$PY" src/drift.py
  "$PY" src/rare_boost.py
  "$PY" src/phase1_importance.py --sample 3000 --repeats 3
  "$PY" src/feature_selection.py --cv 5 --seeds 0 1 2 3 4
  "$PY" src/model_feature_sweep.py --cv 5 --seeds 0 1 2
  "$PY" src/nontabular_feature_sweep.py --sections all --epochs-ae 150 --epochs-seq 8 --folds-seq 3
  "$PY" src/operating_point.py
  "$PY" src/nested_threshold.py
  "$PY" src/merge_classes.py
  "$PY" src/rules_baseline.py
  "$PY" src/nested_selection.py
  "$PY" src/train_final.py
  "$PY" src/tsne_plot.py
  "$PY" src/label_ceiling.py
  "$PY" src/background_bench.py
  "$PY" src/benign_augment.py
  "$PY" src/origin_features.py
  "$PY" src/multiclass_v2.py
  "$PY" src/multiclass_final.py
  "$PY" src/extractor_features.py
  "$PY" src/ae_alarm.py
  "$PY" src/ft_transformer.py --seeds 3 --epochs 25
  "$PY" src/phase1_on_phase2.py
  "$PY" src/make_final_figs.py
  "$PY" src/make_aic_figs.py
  "$PY" src/make_slides_figs.py
else
  step "8/8 skipped: deep-learning experiments (use --full)"
fi

step "tidy the figure folder"
"$PY" src/tidy_figs.py

step "compile report and slides"
(cd reports && pdflatex -interaction=nonstopmode report_phase2.tex >/dev/null &&
               pdflatex -interaction=nonstopmode report_phase2.tex >/dev/null)
(cd reports && pdflatex -interaction=nonstopmode slides_phase2.tex >/dev/null &&
               pdflatex -interaction=nonstopmode slides_phase2.tex >/dev/null)

step "check the report against the artefacts"
"$PY" src/check_report.py

echo
echo "done."
