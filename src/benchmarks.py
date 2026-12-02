"""Benchmark fusion models for Table 9, trained on the same patient-level folds as the proposed pipeline.

FCoTNet and OsteoNet read the lumbar radiographs, End2End and ViT-CNN read the CT slices; all four fuse the same clinical
vector. These are replicated benchmark models, built from the architecture descriptions in the LUMOS paper [1].
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roi_compare as rc  # noqa: E402

CLIN_HIDDEN = 32


def imagenet(x):
    return ((x * 0.5 + 0.5 - rc.MEAN) / rc.STD).repeat(1, 3, 1, 1)


def clin_branch(clin_dim, dropout):
    if clin_dim == 0:
        return None
    return nn.Sequential(nn.Linear(clin_dim, CLIN_HIDDEN), nn.ReLU(inplace=True), nn.Dropout(dropout),
                         nn.Linear(CLIN_HIDDEN, CLIN_HIDDEN), nn.ReLU(inplace=True))


def fuse(f, clin, c):
    return f if clin is None else torch.cat([f, clin(c)], 1)


class CoT(nn.Module):
    """Contextual-transformer block (static 3x3 key context + dynamic attention-weighted values), simplified."""

    def __init__(self, c, k=3):
        super().__init__()
        self.key = nn.Sequential(nn.Conv2d(c, c, k, padding=k // 2, groups=4, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.val = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
        self.att = nn.Sequential(nn.Conv2d(2 * c, c // 2, 1, bias=False), nn.BatchNorm2d(c // 2), nn.ReLU(inplace=True),
                                 nn.Conv2d(c // 2, c, 1))

    def forward(self, x):
        k1, v = self.key(x), self.val(x)
        return k1 + torch.sigmoid(self.att(torch.cat([k1, x], 1))) * v


class FCoTNet(nn.Module):
    """ResNet-18 trunk, a CoT block on the last stage, and a learned weighted fusion of the stage-2/3/4 features."""

    def __init__(self, clin_dim, dropout=0.3, pretrained=True):
        super().__init__()
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.ModuleDict({"l1": nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1), "l2": m.layer2,
                                   "l3": m.layer3, "l4": m.layer4})
        self.cot = CoT(512)
        self.proj = nn.ModuleList([nn.Linear(c, 128) for c in (128, 256, 512)])
        self.w = nn.Parameter(torch.zeros(3))
        self.clin = clin_branch(clin_dim, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128 + (CLIN_HIDDEN if clin_dim else 0), 3))

    def forward(self, x, c=None):
        x = self.stem["l1"](imagenet(x))
        f2 = self.stem["l2"](x)
        f3 = self.stem["l3"](f2)
        f4 = self.cot(self.stem["l4"](f3))
        feats = [p(f.mean((2, 3))) for p, f in zip(self.proj, (f2, f3, f4))]
        w = torch.softmax(self.w, 0)
        return self.head(fuse(sum(wi * fi for wi, fi in zip(w, feats)), self.clin, c))


class OsteoNet(nn.Module):
    """VGG-11 (batch norm) features with channel and spatial attention on the last feature map."""

    def __init__(self, clin_dim, dropout=0.3, pretrained=True):
        super().__init__()
        v = torchvision.models.vgg11_bn(weights=torchvision.models.VGG11_BN_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = v.features
        self.ch = nn.Sequential(nn.Linear(512, 64), nn.ReLU(inplace=True), nn.Linear(64, 512))
        self.sp = nn.Conv2d(2, 1, 7, padding=3)
        self.clin = clin_branch(clin_dim, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512 + (CLIN_HIDDEN if clin_dim else 0), 3))

    def forward(self, x, c=None):
        f = self.stem(imagenet(x))
        f = f * torch.sigmoid(self.ch(f.mean((2, 3))) + self.ch(f.amax((2, 3))))[:, :, None, None]
        f = f * torch.sigmoid(self.sp(torch.cat([f.mean(1, keepdim=True), f.amax(1, keepdim=True)], 1)))
        return self.head(fuse(f.mean((2, 3)), self.clin, c))


class End2End(nn.Module):
    """U-Net trained jointly for bone segmentation (HU > 150 pseudo-mask) and classification from its bottleneck."""

    def __init__(self, clin_dim, dropout=0.3):
        super().__init__()
        self.net = rc.UNet()
        self.clin = clin_branch(clin_dim, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(256 + (CLIN_HIDDEN if clin_dim else 0), 3))
        self.last_seg = None
        self.net.bott.register_forward_hook(lambda m, i, o: setattr(self, "_bott", o))

    def forward(self, x, c=None):
        self.last_seg = self.net(x)
        return self.head(fuse(self._bott.mean((2, 3)), self.clin, c))

    def seg_loss(self, xb_u8):
        return rc.seg_loss(self.last_seg, rc.seg_target(xb_u8))


BENCH = [("FCoTNet", "X-ray + clinical", lambda a: (lambda d: FCoTNet(d, a.dropout)), "xray"),
         ("OsteoNet", "X-ray + clinical", lambda a: (lambda d: OsteoNet(d, a.dropout)), "xray"),
         ("End2End", "CT + clinical", lambda a: (lambda d: End2End(d, a.dropout)), "ct"),
         ("ViT-CNN", "CT + clinical", lambda a: None, "ct")]  # None = the repo's ViT-CNN


def find_xray(data_dir):
    pts = {}
    for root, dirs, files in os.walk(data_dir):
        dirs[:] = [d for d in dirs if d != "__MACOSX"]
        m = re.fullmatch(r"lumos_x_0*(\d+)", os.path.basename(root), re.I)
        if m:
            pts.setdefault(int(m.group(1)), []).extend(sorted(os.path.join(root, f) for f in files
                                                              if f.lower().endswith(".dcm") and not f.startswith("._")))
    return pts


def xray_to_u8(path):
    ds = pydicom.dcmread(path)
    a = ds.pixel_array.astype(np.float32)
    if a.ndim > 2:
        a = a[0]
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        a = a.max() - a
    lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.7)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    t = F.interpolate(torch.from_numpy(a)[None, None], size=(rc.STORE, rc.STORE), mode="bilinear", align_corners=False)
    return (t[0, 0] * 255).round().clamp(0, 255).to(torch.uint8).numpy()


def load_xray(args, labels, keep):
    cache = os.path.join(args.out_dir, "cache_xray.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["X"], z["y"], z["pids"]
    imgs, ys, ids = [], [], []
    for pid, files in sorted(find_xray(args.data_dir).items()):
        if pid in keep:
            for f in files:
                imgs.append(xray_to_u8(f))
                ys.append(labels[pid])
                ids.append(pid)
    missing = sorted(keep - set(ids))
    print(f"radiographs: {len(imgs)} images from {len(set(ids))} patients; {len(missing)} CT patients have no radiograph", flush=True)
    X, y, p = np.stack(imgs), np.array(ys), np.array(ids)
    np.savez(cache, X=X, y=y, pids=p)
    return X, y, p


def run(args):
    out = os.path.join(args.out_dir, "benchmark")
    os.makedirs(out, exist_ok=True)
    X, y, pids = rc.load_slices(args)
    _, labels = rc.read_labels(args.data_dir)
    keep = set(int(p) for p in pids.tolist())
    rc.load_clinical(args, sorted(keep))
    src = {"ct": (X, y, pids), "xray": load_xray(args, labels, keep)}
    wanted = [m for m in args.models.split(",") if m]
    for k in range(args.folds):
        parts = rc.make_fold(pids, y, k, args.folds, args.seed)
        for name, _, make, which in BENCH:
            path = os.path.join(out, f"pred_{name}_fold{k}.csv")
            if name not in wanted or os.path.exists(path):
                continue
            print(f"\n=== fold {k + 1}/{args.folds}: {name} ({args.final_epochs} epochs) ===", flush=True)
            fold = rc.build_fold(*src[which], parts)
            crop = lambda s: rc.make_crops("unsegmented", fold["X" + s], None, {})
            data = {"Xtr": crop("tr"), "ytr": fold["ytr"], "Xva": crop("va"), "yva": fold["yva"], "Ctr": fold["Ctr"], "Cva": fold["Cva"]}
            model, _, _ = rc.train_classifier(data, args.final_epochs, args, args.seed, build=make(args))
            probs = torch.softmax(rc.forward_logits(model, crop("te"), fold["Cte"]), 1).cpu().numpy()
            uniq, yy, pp = rc.patient_pool(probs, fold["yte"].cpu().numpy(), fold["pte"])
            pd.DataFrame({"patient_id": uniq, "fold": k, "true_label": yy, "p_normal": pp[:, 0], "p_osteopenia": pp[:, 1],
                          "p_osteoporosis": pp[:, 2]}).to_csv(path, index=False)
            del model, data
            torch.cuda.empty_cache()
    rows = []
    for name, modality, _, _ in BENCH:
        files = [os.path.join(out, f"pred_{name}_fold{k}.csv") for k in range(args.folds)]
        if name in wanted and all(os.path.exists(f) for f in files):
            pd.concat([pd.read_csv(f) for f in files]).sort_values("patient_id").to_csv(os.path.join(out, f"pred_{name}.csv"), index=False)
            rows.append({"model": name, "modality": modality, "pred_file": f"pred_{name}.csv"})
    pd.DataFrame(rows, columns=["model", "modality", "pred_file"]).to_csv(os.path.join(out, "benchmarks.csv"), index=False)
    print("benchmark manifest:", os.path.join(out, "benchmarks.csv"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.environ.get("LUMOS_DIR", "data/LUMOS"))
    ap.add_argument("--out_dir", default=os.environ.get("OUT_DIR", "outputs"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--final_epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--subset_patients", type=int, default=0)
    ap.add_argument("--models", default=",".join(n for n, *_ in BENCH))
    a = ap.parse_args()
    rc.require_gpu()
    run(a)
