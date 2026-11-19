"""Check that the numbers in the report still match the regenerated artefacts.

Every claim is either an exact value (must appear in the .tex) or an interval
(used for timings, which depend on the machine load; the measured value must
fall inside the range the report quotes).
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REP = os.path.join(BASE, "reports")


def load(name):
    with open(os.path.join(REP, name)) as f:
        return json.load(f)


def main():
    tex_path = os.path.join(REP, "report_phase2.tex")
    slides_path = os.path.join(REP, "slides_phase2.tex")
    tex = open(tex_path).read().replace("\\,", "")
    slides = open(slides_path).read()

    bs = load("metrics_p2_binary_screen.json")
    ms = load("metrics_p2_multi_screen.json")
    bh = load("metrics_p2_binary_holdout.json")
    ca = load("metrics_p2_cascade_grouped.json")["variants"]
    rb = load("metrics_p2_robust_final.json")
    r2 = load("metrics_p2_robust.json")
    ae = load("metrics_p2_ae.json")
    bn = load("metrics_p2_bottleneck.json")
    lab = load("metrics_p2_labeller.json")
    kf = load("metrics_p2_kfold.json")
    cg = load("cross_group.json")["groups"]
    db = load("diagnostics_binary.json")
    dm = load("diagnostics_multi.json")
    fs = load("metrics_p2_feature_selection.json")
    nt = load("metrics_p2_nontabular_feature_sweep.json")

    exact = [
        ("tree CV", f"{bs['tree_depth_20']['f1_macro']:.3f}"),
        ("MLP CV", f"{bs['mlp_100']['f1_macro']:.3f}"),
        ("multi CV", f"{ms['tree_depth_20']['f1_macro']:.3f}"),
        ("multi top7", f"{fs['results']['top_7']['multi']:.3f}"),
        ("cascade top7", f"{nt['cascade']['top_7']['variants']['mlp_all']:.3f}"),
        ("robust top7", f"{nt['robust_mlp']['top_7']['shift_f1']:.3f}"),
        ("robust multi top7", f"{nt['robust_mlp']['top_7']['shift_multi_f1']:.3f}"),
        ("gru top7", f"{nt['gru']['top_7']['f1_macro']:.3f}"),
        ("lstm top7", f"{nt['lstm']['top_7']['f1_macro']:.3f}"),
        ("ae all", f"{nt['autoencoder']['all_11']['f1_macro']:.3f}"),
        ("ae top7", f"{nt['autoencoder']['top_7']['f1_macro']:.3f}"),
        ("dedup MLP", f"{bh['mlp']['f1_macro']:.3f}"),
        ("dedup tree", f"{bh['tree']['f1_macro']:.3f}"),
        ("dedup RF", f"{bh['rf']['f1_macro']:.3f}"),
        ("cascade", f"{ca['mlp_attacks']['f1_macro']:.3f}"),
        ("cascade FN", str(ca['mlp_attacks']['false_negatives'])),
        ("cascade FP", str(ca['mlp_attacks']['false_positives'])),
        ("shift baseline", f"{rb['shift']['baseline_mlp'][0]:.3f}"),
        ("shift robust", f"{rb['shift']['robust_mlp'][0]:.3f}"),
        ("stress", f"{rb['stress']['baseline_mlp'][0]:.3f}"),
        ("calibrated F1", f"{100 * r2['benchmark']['shift']['thr_0.921']['f1']:.1f}"),
        ("calibrated FAR", f"{100 * r2['benchmark']['shift']['thr_0.921']['far']:.1f}"),
        ("AE AUC", f"{ae['over']['auc']:.3f}"),
        ("bottleneck 4D", f"{bn['variants']['AE under 4']['binary_f1']:.3f}"),
        ("labeller flows matched", str(lab['flows']['matched'])),
        ("labeller flows total", str(lab['flows']['reference'])),
        ("labeller windows", str(lab['windows']['reference'])),
        ("kfold k=5", f"{kf['binary']['sweep']['ks']['5']['pooled']:.3f}"),
        ("Group A F1", f"{cg['Group A']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("Group B F1", f"{cg['Group B']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("Group C F1", f"{cg['Group C']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("Group D F1", f"{cg['Group D']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("cross-group flows", str(sum(g['pooled']['n_flows'] for g in cg.values()))),
        ("binary size MB", f"{db['timing_mlp']['model_size_mb']:g}"),
        ("multi size MB", f"{dm['timing_mlp']['model_size_mb']:g}"),
    ]

    # timings: measured value must fall inside the range quoted in the report
    tin = db["timing_mlp"]["train_seconds"]
    tpred = db["timing_mlp"]["predict_ms_per_1000"]
    mtr = dm["timing_mlp"]["train_seconds"]
    mpr = dm["timing_mlp"]["predict_ms_per_1000"]
    intervals = [
        ("binary train", tin, (1.5, 3.5)),
        ("binary predict", tpred, (6.0, 9.0)),
        ("multi train", mtr, (3.5, 7.0)),
        ("multi predict", mpr, (6.0, 8.0)),
    ]

    bad = 0
    for name, text in exact:
        ok = text in tex
        bad += not ok
        print(("ok   " if ok else "FAIL "), f"{name:20s} {text}")

    for name, value, (lo, hi) in intervals:
        inside = lo <= value <= hi
        quoted = f"{lo:g}--{hi:g}" in tex or f"{lo:g}--{hi:g}" in slides
        if not quoted:
            print("skip ", f"{name:20s} {value:.2f} in [{lo}, {hi}] (not quoted)")
            continue
        bad += not inside
        print(("ok   " if inside else "FAIL "), f"{name:20s} {value:.2f} in [{lo}, {hi}] quoted={quoted}")

    # the slide deck must not keep the stale single-value timings
    stale = re.search(r"\b6\.2\\,ms\b", slides) or re.search(r"6\.3\\,ms", tex)
    if stale:
        bad += 1
        print("FAIL  stale single-value timing still present")

    print(f"\n{'PASS' if bad == 0 else 'FAIL'}: {bad} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
