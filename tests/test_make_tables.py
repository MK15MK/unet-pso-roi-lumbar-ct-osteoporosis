"""Structure test on synthetic predictions (not results): all result tables are written with the expected columns."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from make_tables import COLS, NAMES, STRATEGIES, make_tables  # noqa: E402

TAG = "p10i5_clin"


def synth(rng, y, folds, skill):
    p = rng.dirichlet(np.ones(3), len(y)) * (1 - skill)
    p[np.arange(len(y)), y] += skill
    return pd.DataFrame({"patient_id": np.arange(len(y)), "fold": folds, "true_label": y, "p_normal": p[:, 0],
                         "p_osteopenia": p[:, 1], "p_osteoporosis": p[:, 2]})


def test_ten_tables(tmp_path):
    rng = np.random.default_rng(0)
    y = np.tile([0, 1, 2], 60)
    folds = np.arange(len(y)) % 5
    out = str(tmp_path)
    for i, m in enumerate([m for _, m in STRATEGIES] + ["clinical_only"]):
        for k in range(5):
            synth(rng, y, folds, 0.3 + 0.05 * i)[folds == k].to_csv(os.path.join(out, f"pred_{TAG}_{m}_fold{k}.csv"), index=False)
    for k in range(5):
        synth(rng, y, folds, 0.5)[folds == k].to_csv(os.path.join(out, f"pred_p10i5_img_pso_roi_fold{k}.csv"), index=False)
    json.dump({"folds": 5, "val_fraction": 0.1765}, open(os.path.join(out, "run_config.json"), "w"))
    os.makedirs(os.path.join(out, "mask_validation"))
    rows = [[p, "normal", s, m, .6, .5, .8, .6, .5, 4.0, 6.0, 90.0] for p in range(4) for s in range(3)
            for m in ("HU>150", "watershed", "Otsu", "k-means")]
    pd.DataFrame(rows, columns=["pid", "cls", "slice", "method", "dice", "iou", "precision", "recall", "core_recall",
                                "hd95_mm", "centroid_shift_mm", "align_meanHU"]).to_csv(
        os.path.join(out, "mask_validation", "slice_metrics.csv"), index=False)

    make_tables(out, TAG, n_boot=50, n_perm=50)
    for i in range(1, 11):
        df = pd.read_csv(os.path.join(out, "tables", NAMES[i] + ".csv"), encoding="utf-8-sig")
        if COLS[i]:
            assert list(df.columns) == COLS[i], i
        if i != 9:  # table 9 needs the separate benchmark run
            assert len(df) > 0, i
    assert len(pd.read_csv(os.path.join(out, "tables", NAMES[2] + ".csv"))) == 6
    assert len(pd.read_csv(os.path.join(out, "tables", NAMES[8] + ".csv"))) == 5
