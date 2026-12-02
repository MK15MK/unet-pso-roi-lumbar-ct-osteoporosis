"""Shape and training-loop checks for the benchmark models on random tensors (no data, no pretrained weights)."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import benchmarks as bm  # noqa: E402
import roi_compare as rc  # noqa: E402

BUILDERS = {"FCoTNet": lambda d: bm.FCoTNet(d, pretrained=False), "OsteoNet": lambda d: bm.OsteoNet(d, pretrained=False),
            "End2End": lambda d: bm.End2End(d)}


@pytest.mark.parametrize("name", BUILDERS)
def test_forward_shape(name):
    m = BUILDERS[name](8).eval()
    out = m(torch.randn(2, 1, rc.IMG, rc.IMG), torch.randn(2, 8))
    assert out.shape == (2, 3) and torch.isfinite(out).all()


def test_end2end_seg_loss_is_finite():
    m = bm.End2End(8)
    m(torch.randn(2, 1, rc.IMG, rc.IMG), torch.randn(2, 8))
    assert torch.isfinite(m.seg_loss(torch.randint(0, 255, (2, 1, rc.IMG, rc.IMG), dtype=torch.uint8)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="train_classifier runs on the GPU")
@pytest.mark.parametrize("name", BUILDERS)
def test_train_classifier_runs(name):
    n, dev = 16, rc.DEV
    data = {"Xtr": torch.randint(0, 255, (n, 1, rc.IMG, rc.IMG), dtype=torch.uint8, device=dev),
            "ytr": torch.randint(0, 3, (n,), device=dev), "Ctr": torch.randn(n, 8, device=dev),
            "Xva": torch.randint(0, 255, (8, 1, rc.IMG, rc.IMG), dtype=torch.uint8, device=dev),
            "yva": torch.randint(0, 3, (8,), device=dev), "Cva": torch.randn(8, 8, device=dev)}
    args = SimpleNamespace(dropout=0.3, lr=3e-4, wd=0.05, batch=8)
    model, _, loss = rc.train_classifier(data, 1, args, 0, quiet=True, build=BUILDERS[name])
    assert loss == loss
