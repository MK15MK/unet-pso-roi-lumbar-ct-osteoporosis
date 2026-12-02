"""One command for the whole study: benchmark models, proposed pipeline, mask validation; leaves only the result tables.

    python src/run_all.py --data_dir <LUMOS folder> --results <folder for the tables>
"""
import argparse
import os
import shutil
import subprocess
import sys

import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
from make_tables import NAMES  # noqa: E402

TAG = "p10i5_clin"
METHODS = "unsegmented,unet_default,pso_only,mpa_only,woa_only,pso_roi"


def steps(data_dir, work):
    paths = ["--data_dir", data_dir, "--out_dir", work]
    return [("benchmark models", ["benchmarks.py", *paths]),
            ("proposed pipeline and comparisons", ["roi_compare.py", *paths, "--methods", METHODS]),
            ("image-only run", ["roi_compare.py", *paths, "--no-clinical", "--methods", "pso_roi"]),
            ("mask validation", ["mask_validation.py"]),
            ("result tables", ["make_tables.py", "--out_dir", work, "--tag", TAG])]


def preflight(data_dir):
    """Fail in the first minute, not after hours of training."""
    import nibabel, openpyxl, pydicom, SimpleITK, skimage  # noqa: F401,E401
    import roi_compare as rc
    rc.require_gpu()
    if not shutil.which("TotalSegmentator"):
        raise SystemExit("TotalSegmentator command not found (pip install totalsegmentator, in the active environment)")
    _, labels = rc.read_labels(data_dir)
    n = len(set(labels) & set(rc.find_ct_patients(data_dir)))
    if not n:
        raise SystemExit(f"no labelled CT patients found in {data_dir}")
    print(f"dataset: {n} labelled CT patients", flush=True)


def publish(work, results):
    """Copy the ten tables to results and delete the work folder; keep the work folder if any table is missing or empty."""
    src = [os.path.join(work, "tables", NAMES[i] + ".csv") for i in sorted(NAMES)]
    bad = [os.path.basename(p) for p in src if not os.path.exists(p) or pd.read_csv(p, encoding="utf-8-sig").empty]
    if bad:
        raise SystemExit(f"incomplete tables {bad}; intermediate files kept in {work}")
    os.makedirs(results, exist_ok=True)
    for p in src:
        shutil.copy2(p, results)
    shutil.rmtree(work)
    print(f"\ndone: {len(src)} tables in {results}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.environ.get("LUMOS_DIR", "data/LUMOS"))
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    data_dir, results = os.path.abspath(a.data_dir), os.path.abspath(a.results)
    work = results + "_work"  # holds checkpoints so an interrupted run resumes; removed after success
    preflight(data_dir)
    env = {**os.environ, "LUMOS_DIR": data_dir, "OUT_DIR": work}
    for i, (name, cmd) in enumerate(steps(data_dir, work), 1):
        print(f"\n########## step {i}/5: {name} ##########", flush=True)
        subprocess.run([sys.executable, os.path.join(SRC, cmd[0]), *cmd[1:]], env=env, check=True)
    publish(work, results)


if __name__ == "__main__":
    main()
