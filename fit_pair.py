"""Fit three dual-view classifiers on validation data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch

from predict import ROOT, batches, load_model, read_rgb, select_device


@torch.inference_mode()
def features(name, path, ids, folder, device):
    model, transform = load_model(path, device, name)
    transform(read_rgb(folder / (ids[0] + ".png")))
    values = []
    for x in batches(ids, folder, transform, 24, 4):
        x = x.to(device)
        logits = model(torch.cat([x, x.flip(3)]))
        values.append((logits[:, 1] - logits[:, 0]).reshape(2, -1).cpu().numpy())
    return np.concatenate(values, axis=1).T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing the three best checkpoints")
    dest = parser.parse_args().folder
    names = ("efficientnet_b0", "convnext_tiny", "vit_small")
    output = dest / "023loss.json"

    if output.exists():
        parser.error("Use a new folder to preserve existing fusion parameters")
    val = ROOT / "Dataset/val"
    with (val / "metadata.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    labels = [int(r["label"]) for r in rows]
    device = select_device("auto")
    torch.set_num_threads(2)
    x = np.column_stack([
        features(name, dest / f"{name}_best.pt", ids, val / "images", device)
        for name in names
    ]).astype(float)
    lr = LogisticRegression(C=0.01, max_iter=500).fit(x, labels)
    with output.open("x", encoding="utf8") as f:
        json.dump(dict(models=["B0", "Conv", "Small"], coef=lr.coef_[0].tolist(),
                       bias=float(lr.intercept_[0])), f, indent=2)
    print(output)


if __name__ == "__main__":
    main()
