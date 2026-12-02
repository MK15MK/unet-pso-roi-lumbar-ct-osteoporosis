"""Writes the result tables as separate CSV files from the saved per-patient test predictions.

Run automatically at the end of roi_compare.py, or on its own:  python src/make_tables.py --tag p10i5_clin
Every number is computed from files on disk; a table whose input files are missing is still written (header only) and a warning is printed.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from pool_results import PROB_COLS, holm, load_method, metric_row

PROPOSED = "pso_roi"
STRATEGIES = [("Uncropped slice", "unsegmented"), ("U-Net only", "unet_default"), ("PSO only", "pso_only"),
              ("MPA only", "mpa_only"), ("WOA only", "woa_only"), ("Proposed", PROPOSED)]
CLASSES = ["Normal", "Osteopenia", "Osteoporosis"]
MASK_METHODS = [("HU > 150 (used)", "HU>150"), ("Watershed", "watershed"), ("Otsu", "Otsu"), ("k-means", "k-means")]
EN = "–"
PERF = [("Balanced accuracy", "balanced_accuracy"), ("Macro-F1", "f1_macro"), ("Macro recall", "recall_macro"),
        ("Macro precision", "precision_macro"), ("AUC", "auc_ovr_macro"), ("MCC", "mcc"), ("Brier score", "brier_score")]
NAMES = {1: "table_01_cohort_composition", 2: "table_02_crop_strategy_performance", 3: "table_03_classwise_recall",
         4: "table_04_osteoporosis_diagnostic", 5: "table_05_modality_comparison", 6: "table_06_calibration",
         7: "table_07_foldwise_performance", 8: "table_08_balanced_accuracy_differences",
         9: "table_09_benchmark_models", 10: "table_10_mask_agreement"}
COLS = {
    1: ["Item", "Value"],
    2: ["Strategy", "Balanced accuracy", "Macro-F1", "Macro recall", "Macro precision", "AUC", "MCC", "κ", "Brier"],
    3: ["Class", "Patients (n)", "Correctly classified (n)", "Recall"],
    4: ["Metric", "Value"],
    5: ["Metric", "Clinical-only", "Image-only", "Multimodal (proposed)"],
    6: ["Probability bin", "Normal N", "Normal predicted / observed", "Osteopenia N", "Osteopenia predicted / observed",
        "Osteoporosis N", "Osteoporosis predicted / observed"],
    7: None,  # fold columns depend on the number of folds
    8: ["Comparison", "Comparison type", "Proposed balanced accuracy", "Comparator balanced accuracy",
        "Difference (percentage points)", "Approximate 95% CI", "p", "Holm-adjusted p"],
    9: ["Model", "Modality", "Balanced accuracy", "Macro recall", "Macro precision", "AUC", "MCC", "κ", "Brier score"],
    10: ["Method", "Dice (SD)", "IoU", "Precision", "Recall", "Core recall", "HD95 (mm)", "Centre shift (mm)"],
}


def warn(msg):
    print(f"make_tables: {msg}", file=sys.stderr, flush=True)


def f3(x):
    return round(float(x), 3)


def bal_acc(y, pred):
    return float(np.mean([(pred[y == c] == c).mean() for c in range(3) if (y == c).any()]))


def pvalue(p):
    return "<0.001" if p < 0.001 else round(float(p), 3)


def probs(df):
    return df["true_label"].to_numpy(), df[PROB_COLS].to_numpy()


def table_1(d, cfg):
    y = d["true_label"].to_numpy()
    n = len(y)
    per_fold = d.groupby("fold").size()
    test_n = str(per_fold.min()) if per_fold.min() == per_fold.max() else f"{per_fold.min()}{EN}{per_fold.max()}"
    rows = [["CT patients", n]] + [[c, f"{int((y == i).sum())} ({100 * (y == i).sum() / n:.1f}%)"] for i, c in enumerate(CLASSES)]
    rows += [["Folds", f"{cfg['folds']}, label-stratified, patient-level"], ["Test patients per fold", test_n],
             ["Validation fraction", f"{100 * cfg['val_fraction']:.2f}% of non-test patients"]]
    return rows


def table_2(data):
    rows = []
    for label, m in STRATEGIES:
        if m not in data:
            warn(f"table 2: no predictions for {m}")
            continue
        r = metric_row(*probs(data[m]))
        rows.append([label] + [f3(r[k]) for k in ("balanced_accuracy", "f1_macro", "recall_macro", "precision_macro",
                                                   "auc_ovr_macro", "mcc", "cohen_kappa", "brier_score")])
    return rows


def table_3(d):
    y, p = probs(d)
    pred = p.argmax(1)
    rows = [[c, int((y == i).sum()), int(((y == i) & (pred == i)).sum()), f3(((y == i) & (pred == i)).sum() / max((y == i).sum(), 1))]
            for i, c in enumerate(CLASSES)]
    rows.append(["Overall accuracy", len(y), int((y == pred).sum()), f3((y == pred).mean())])
    return rows


def table_4(d):
    y, p = probs(d)
    pos, hit = y == 2, p.argmax(1) == 2
    tp, fn, tn, fp = int((pos & hit).sum()), int((pos & ~hit).sum()), int((~pos & ~hit).sum()), int((~pos & hit).sum())
    ratio = lambda a, b: f3(a / b) if b else "n/a"
    return [["Sensitivity", ratio(tp, tp + fn)], ["Specificity", ratio(tn, tn + fp)], ["True positives (TP)", tp],
            ["False negatives (FN)", fn], ["True negatives (TN)", tn], ["False positives (FP)", fp],
            ["Positive predictive value", ratio(tp, tp + fp)], ["Negative predictive value", ratio(tn, tn + fn)]]


def table_5(clin, img, multi):
    cell = lambda d, k: f3(metric_row(*probs(d))[k]) if d is not None else "n/a"
    rows = [["Input features", "Age, sex, BMI", "CT vertebral crops", "CT + six clinical features"]]
    return rows + [[name, cell(clin, k), cell(img, k), cell(multi, k)] for name, k in PERF]


def table_6(d, bins=10):
    y, p = probs(d)
    edges = np.linspace(0, 1, bins + 1)
    cols = [[] for _ in range(3)]
    ece = [0.0] * 3
    for k in range(3):
        which = np.minimum((p[:, k] * bins).astype(int), bins - 1)
        for b in range(bins):
            m = which == b
            if m.any():
                pr, ob = p[m, k].mean(), (y[m] == k).mean()
                ece[k] += m.sum() / len(y) * abs(pr - ob)
                cols[k].append((int(m.sum()), f"{pr:.3f} / {ob:.3f}"))
            else:
                cols[k].append((0, "n/a"))
    rows = [[f"{edges[b]:.1f}{EN}{edges[b + 1]:.1f}"] + [v for k in range(3) for v in cols[k][b]] for b in range(bins)]
    rows.append(["Total"] + [v for k in range(3) for v in (len(y), f"ECE {ece[k]:.3f}")])
    return rows


def table_7(d):
    y, p = probs(d)
    folds = d["fold"].to_numpy()
    ks = sorted(set(folds.tolist()))
    per = [metric_row(y[folds == k], p[folds == k]) for k in ks]
    rows = []
    for name, key in PERF:
        v = np.array([r[key] for r in per])
        rows.append([name] + [f3(x) for x in v] + [f"{np.nanmean(v):.3f} ± {np.nanstd(v, ddof=1) if len(v) > 1 else 0.0:.3f}"])
    return ["Metric"] + [f"Fold {k + 1}" for k in ks] + ["Mean ± SD"], rows


def table_8(data, n_boot, n_perm, seed):
    if PROPOSED not in data:
        warn("table 8: no predictions for the proposed method")
        return []
    rng = np.random.default_rng(seed)
    y, p = probs(data[PROPOSED])
    pa = p.argmax(1)
    n = len(y)
    idx = rng.integers(0, n, (n_boot, n))
    rows, pvals = [], []
    for label, m in STRATEGIES[:-1]:
        if m not in data:
            warn(f"table 8: no predictions for {m}")
            continue
        yc, pc = probs(data[m])
        if not np.array_equal(y, yc):
            raise ValueError(f"table 8: {m} was not evaluated on the same patients as the proposed method")
        pb = pc.argmax(1)
        diff = bal_acc(y, pa) - bal_acc(y, pb)
        boot = np.array([bal_acc(y[i], pa[i]) - bal_acc(y[i], pb[i]) for i in idx]) * 100
        lo, hi = np.percentile(boot, [2.5, 97.5])
        hits = 0
        for _ in range(n_perm):
            sw = rng.random(n) < 0.5
            hits += abs(bal_acc(y, np.where(sw, pb, pa)) - bal_acc(y, np.where(sw, pa, pb))) >= abs(diff) - 1e-12
        pv = (1 + hits) / (1 + n_perm)
        primary = m == "unsegmented"
        pvals.append(None if primary else pv)
        rows.append([f"Proposed vs {label[0].lower() + label[1:] if label == 'Uncropped slice' else label}",
                     "Primary" if primary else "Secondary", f3(bal_acc(y, pa)), f3(bal_acc(y, pb)), round(diff * 100, 1),
                     f"{lo:.1f} to {hi:.1f}", pvalue(pv), "n/a"])
    sec = [i for i, v in enumerate(pvals) if v is not None]
    if sec:
        for i, a in zip(sec, holm(np.array([pvals[i] for i in sec]))):
            rows[i][7] = pvalue(a)
    return rows


def table_9(out_dir):
    man = os.path.join(out_dir, "benchmark", "benchmarks.csv")  # columns: model, modality, pred_file
    if not os.path.exists(man):
        warn(f"table 9: {man} not found (the replicated benchmark models are a separate run)")
        return []
    rows = []
    for r in pd.read_csv(man).itertuples():
        m = metric_row(*probs(pd.read_csv(os.path.join(out_dir, "benchmark", r.pred_file))))
        rows.append([r.model, r.modality] + [f3(m[k]) for k in ("balanced_accuracy", "recall_macro", "precision_macro",
                                                               "auc_ovr_macro", "mcc", "cohen_kappa", "brier_score")])
    return rows


def table_10(path):
    if not os.path.exists(path):
        warn(f"table 10: {path} not found (run mask_validation.py first)")
        return []
    df = pd.read_csv(path)
    rows = []
    for label, m in MASK_METHODS:
        s = df[df["method"] == m]
        if s.empty:
            warn(f"table 10: no rows for {m}")
            continue
        per = s.groupby("pid")[["dice", "iou", "precision", "recall", "core_recall", "hd95_mm", "centroid_shift_mm"]].mean()
        mu, sd = per.mean(), per["dice"].std(ddof=1)
        rows.append([label, f"{mu['dice']:.2f} ({sd:.2f})", round(mu["iou"], 2), round(mu["precision"], 2), round(mu["recall"], 2),
                     round(mu["core_recall"], 2), round(mu["hd95_mm"], 1), round(mu["centroid_shift_mm"], 1)])
    return rows


def make_tables(out_dir, tag, img_tag=None, mask_csv=None, n_boot=2000, n_perm=2000, seed=0):
    img_tag = img_tag or tag.replace("_clin", "_img")
    mask_csv = mask_csv or os.path.join(out_dir, "mask_validation", "slice_metrics.csv")
    cfg_path = os.path.join(out_dir, "run_config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else None
    names = {m for _, m in STRATEGIES} | {"clinical_only"}
    data = {m: load_method(out_dir, tag, m) for m in names}
    data = {m: d for m, d in data.items() if d is not None}
    if PROPOSED not in data:
        raise SystemExit(f"no predictions for the proposed method '{PROPOSED}' with tag {tag} in {out_dir}")
    img = load_method(out_dir, img_tag, PROPOSED)
    if img is None:
        warn(f"table 5: no image-only predictions (run roi_compare.py --no-clinical, tag {img_tag})")
    prop = data[PROPOSED]
    if cfg is None:
        warn("table 1: run_config.json not found")
    t7_cols, t7 = table_7(prop)
    tables = {1: (COLS[1], table_1(prop, cfg) if cfg else []), 2: (COLS[2], table_2(data)), 3: (COLS[3], table_3(prop)),
              4: (COLS[4], table_4(prop)), 5: (COLS[5], table_5(data.get("clinical_only"), img, prop)),
              6: (COLS[6], table_6(prop)), 7: (t7_cols, t7), 8: (COLS[8], table_8(data, n_boot, n_perm, seed)),
              9: (COLS[9], table_9(out_dir)), 10: (COLS[10], table_10(mask_csv))}
    outdir = os.path.join(out_dir, "tables")
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for i, (cols, rows) in tables.items():
        path = os.path.join(outdir, NAMES[i] + ".csv")
        pd.DataFrame(rows, columns=cols).to_csv(path, index=False, encoding="utf-8-sig")
        paths.append(path)
    print("\nresult tables written:", *paths, sep="\n  ", flush=True)
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.environ.get("OUT_DIR", "outputs"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--img_tag")
    ap.add_argument("--mask_csv")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make_tables(a.out_dir, a.tag, a.img_tag, a.mask_csv, a.n_boot, a.n_perm, a.seed)
