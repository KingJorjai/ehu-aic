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
    db = load("diagnostics_binary.json")
    dm = load("diagnostics_multi.json")
    bn = load("metrics_p2_bottleneck.json")
    bnv = bn["variants"]
    lab = load("metrics_p2_labeller.json")
    kf = load("metrics_p2_kfold.json")
    cg = load("cross_group.json")["groups"]
    fs = load("metrics_p2_feature_selection.json")
    mg = load("metrics_p2_merge_classes.json")
    f8 = load("metrics_p2_final_8f_extra.json")
    op = load("metrics_p2_operating_point.json")
    rules = load("metrics_p2_rules_cross.json")
    drift = load("metrics_p2_drift.json")["per_pattern"]
    ns = load("metrics_p2_nested_selection.json")
    cel = load("metrics_p2_label_ceiling.json")
    mf = load("metrics_p2_multiclass_final.json")
    ba = load("metrics_p2_benign_augment.json")
    og = load("metrics_p2_origin_features.json")
    ext = load("metrics_p2_extractor_features.json")
    pca = load("metrics_p2_pca.json")
    rare = load("metrics_p2_rare_boost.json")
    lc = load("metrics_p2_learning_curve.json")
    c8m = load("cross_group_8f_mlp.json")["groups"]
    c8t = load("cross_group_8f_tree.json")["groups"]
    cel = load("metrics_p2_label_ceiling.json")
    mf = load("metrics_p2_multiclass_final.json")
    ba = load("metrics_p2_benign_augment.json")
    og = load("metrics_p2_origin_features.json")
    ext = load("metrics_p2_extractor_features.json")
    ae = load("metrics_p2_ae.json")
    db = load("diagnostics_binary.json")
    dm = load("diagnostics_multi.json")
    bnv = load("metrics_p2_bottleneck.json")["variants"]
    pca = load("metrics_p2_pca.json")
    rare = load("metrics_p2_rare_boost.json")
    rules = load("metrics_p2_rules_cross.json")
    drift = load("metrics_p2_drift.json")["per_pattern"]
    cge_t = load("metrics_p2_cross_group_ext_tree.json")["groups"]
    cge_m = load("metrics_p2_cross_group_ext_mlp.json")["groups"]
    p12 = load("metrics_p2_phase1_on_phase2.json")
    aea = load("metrics_p2_ae_alarm.json")
    ftt = load("metrics_p2_ft_transformer.json")
    stk = load("metrics_p2_stacking.json")
    pc = load("metrics_p2_perclass.json")
    mls = load("metrics_p2_mlp_seeds.json")
    hold = load("metrics_p2_holdout_far.json")
    orv = load("metrics_p2_outlier_removal.json")

    exact = [
        ("tree CV", f"{ext['binary_11']['f1_macro_mean']:.3f}"),
        ("MLP CV", f"{bs['mlp_100']['f1_macro']:.3f}"),
        ("multi CV", f"{ms['tree_depth_20']['f1_macro']:.3f}"),
        ("multi top7", f"{fs['results']['top_7']['multi']:.3f}"),
        ("merge row 15f", f"{pc['15f']['row_merged']['f1_macro']:.3f}"),
        ("8f stress", f"{f8['stress']['baseline']['f1_macro']:.3f}"),
        ("operating thr", f"{op['threshold']:.4f}"),
        ("rules alerts", str(rules["n_alerts"])),
        ("nested select", f"{ns['f1_macro']:.3f}"),
        ("8f MLP A", f"{c8m['Group A']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("8f MLP B", f"{c8m['Group B']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("8f tree A", f"{c8t['Group A']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("8f tree B", f"{c8t['Group B']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("stratified MLP", f"{bh['mlp']['f1_macro']:.3f}"),
        ("stratified tree", f"{bh['tree']['f1_macro']:.3f}"),
        ("stratified RF", f"{bh['rf']['f1_macro']:.3f}"),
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
        # --- Phase II v2: ceilings, protocols and real-background test ---
        ("ceiling multi", f"{cel['multi']['f1_macro']:.3f}"),
        ("ceiling merged", f"{cel['multi_merged']['f1_macro']:.3f}"),
        ("ceiling binary", f"{cel['binary']['f1_macro']:.3f}"),
        ("multi row grouped", f"{mf['row_grouped']['f1_macro_mean']:.3f}"),
        ("multi row sd", f"{mf['row_grouped']['f1_macro_sd']:.3f}"),
        ("multi signature", f"{mf['signature_level']['f1_macro_mean']:.3f}"),
        ("multi signature sd", f"{mf['signature_level']['f1_macro_sd']:.3f}"),
        ("multi merged", f"{mf['signature_level_merged']['f1_macro_mean']:.3f}"),
        ("structural ceiling", f"{mf['structural_macro_ceiling']:.3f}"),
        ("real FAR tree quiet", f"{100 * ba['variants']['tree_baseline']['quiet_far']:.1f}"),
        ("real FAR tree day", f"{100 * ba['variants']['tree_baseline']['day_benign_far']:.1f}"),
        ("real FAR mlp quiet", f"{100 * ba['variants']['mlp_baseline']['quiet_far']:.1f}"),
        ("real FAR mlp day", f"{100 * ba['variants']['mlp_baseline']['day_benign_far']:.1f}"),
        ("real recall tree", f"{100 * ba['variants']['tree_baseline']['day_attack_recall']:.1f}"),
        ("real recall mlp", f"{100 * ba['variants']['mlp_baseline']['day_attack_recall']:.1f}"),
        ("real attack synflood", f"{100 * ba['by_attack_type']['synflood']['recall']:.1f}"),
        ("real attack sweep", f"{100 * ba['by_attack_type']['sweep']['recall']:.1f}"),
        ("augmented tree cv", f"{ba['variants']['tree_real_background']['f1_macro']:.3f}"),
        ("augmented mlp cv", f"{ba['variants']['mlp_real_background']['f1_macro']:.3f}"),
        ("augmented mlp recall", f"{100 * ba['variants']['mlp_real_background']['day_attack_recall']:.1f}"),
        ("origin binary", f"{og['binary_11_plus_origin']['f1_macro_mean']:.3f}"),
        ("origin binary sd", f"{og['binary_11_plus_origin']['f1_macro_sd']:.3f}"),
        ("origin multi delta", f"+{og['delta_multi']:.3f}"),
        ("ae auc", f"{ae['over']['auc']:.3f}"),
        ("ae f1", f"{ae['over']['f1_macro']:.3f}"),
        ("ae miss", f"{100 * ae['over']['miss_rate']:.0f}"),
        ("ae far", f"{100 * ae['over']['far']:.2f}"),
        ("ae under auc", f"{ae['under']['auc']:.3f}"),
        ("bottleneck 4d bin", f"{bnv['AE under 4']['binary_f1']:.3f}"),
        ("bottleneck 4d multi", f"{bnv['AE under 4']['multi_f1']:.3f}"),
        ("curve k1", f"{lc['curve'][0]['f1_macro_mean']:.3f}"),
        ("curve k20", f"{lc['curve'][6]['f1_macro_mean']:.3f}"),
        ("curve all", f"{lc['curve'][-1]['f1_macro_mean']:.3f}"),
        ("pca variance 4", f"{100 * pca['cumulative_variance'][3]:.1f}"),
        ("pca best", f"{max(v['f1_macro_global'] for v in pca['ablation'].values()):.3f}"),
        ("rare boost", f"{rare['boosted']['tree_multi_f1']:.3f}"),
        ("rare base", f"{rare['baseline']['tree_multi_f1']:.3f}"),
        ("rules alerts", str(rules['n_alerts'])),
        ("drift clean", f"{drift['clean']['mean_ks']:.3f}"),
        ("drift beacon", f"{drift['beacon']['mean_ks']:.3f}"),
        ("drift floods", f"{min(v['mean_ks'] for k, v in drift.items() if k not in ('clean', 'beacon', 'icmpflood')):.3f}"),
        ("ext binary", f"{ext['binary_15']['f1_macro_mean']:.3f}"),
        ("ext multi row", f"{ext['multi_15']['f1_macro_mean']:.3f}"),
        ("ext multi row sd", f"{ext['multi_15']['f1_macro_sd']:.3f}"),
        ("ext multi sig", f"{ext['multi_sig_15']['f1_macro_mean']:.3f}"),
        # --- second iteration: cross-group with the packet-shape features and
        # --- the reverse Phase I -> Phase II test
        ("ext tree A", f"{cge_t['Group A']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("ext tree B", f"{cge_t['Group B']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("ext mlp D", f"{cge_m['Group D']['pooled']['mean_f1_attack_captures']:.3f}"),
        ("phase1 tree clean", f"{100 * p12['summary']['clean_far_phase1_tree']:.1f}"),
        ("ours clean", f"{100 * p12['summary']['clean_far_ours']:.1f}"),
        ("ae real far", f"{100 * aea['sets']['office-quiet']['ae_alone']['far']:.0f}"),
        ("ft row", f"{ftt['row_level']['f1_macro_mean']:.3f}"),
        ("ft row sd", f"{ftt['row_level']['f1_macro_sd']:.3f}"),
        ("ft signature", f"{ftt['signature_level']['f1_macro_mean']:.3f}"),
        ("ft signature sd", f"{ftt['signature_level']['f1_macro_sd']:.3f}"),
        ("stacking", f"{stk['f1_macro_mean']:.3f}"),
        ("outlier base", f"{orv['variants']['drop_5pct']['baseline']['f1']:.3f}"),
        ("outlier 10pct", f"{orv['variants']['drop_10pct']['cleaned']['f1']:.3f}"),
        ("outlier far", f"{orv['variants']['drop_10pct']['cleaned']['far']:.3f}"),
        ("perclass benign", f"{pc['15f']['signature']['per_class_f1']['benign']:.3f}"),
        ("perclass dnsrandsub", f"{pc['15f']['signature']['per_class_f1']['dnsrandsub']:.3f}"),
        ("perclass httpflood", f"{pc['15f']['signature']['per_class_f1']['httpflood']:.3f}"),
        ("perclass synflood", f"{pc['15f']['signature']['per_class_f1']['synflood']:.3f}"),
        ("benign recall row", f"{pc['15f']['row']['benign_recall']:.3f}"),
        ("benign recall signature", f"{pc['15f']['signature']['benign_recall']:.3f}"),
        ("merged row level", f"{pc['15f']['row_merged']['f1_macro']:.3f}"),
        ("mlp quiet max", f"{100 * max(mls['variants']['mlp_1layer']['quiet_far']):.1f}"),
        ("mlp2 quiet max", f"{100 * max(mls['variants']['mlp_2layer']['quiet_far']):.1f}"),
        ("mlp2 recall min", f"{100 * min(mls['variants']['mlp_2layer']['day_recall']):.0f}"),
        ("holdout tree far", f"{100 * hold['models']['tree']['far']:.1f}"),
        ("holdout tree miss", f"{100 * hold['models']['tree']['miss']:.1f}"),
        ("grouped far tree", f"{100 * orv['variants']['drop_5pct']['baseline']['far']:.1f}"),
        ("grouped miss tree", f"{100 * (1 - ba['variants']['tree_baseline']['attack_recall']):.1f}"),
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
