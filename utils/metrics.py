"""Overlapping cubic windows and case-averaged organ Dice."""
from itertools import product
import numpy as np
from .incremental import ORGANS


def sliding_window(volume, side, classes, predict):
    padded = np.pad(volume, [(0, max(0, side-n)) for n in volume.shape])
    axes = []
    for n in padded.shape:
        last = n-side
        axes.append(sorted(set(range(0, last+1, side//2)) | {last}))
    scores = np.zeros((classes, *padded.shape), dtype=np.float32)
    for start in product(*axes):
        sl = tuple(slice(i, i+side) for i in start)
        logits = predict(padded[sl].copy()[None, None])
        if logits.shape != (1, classes, side, side, side) or not np.isfinite(logits).all():
            raise ValueError("Invalid patch logits")
        scores[(slice(None), *sl)] += logits[0]
    # Dividing each voxel by its coverage count leaves the winning class unchanged.
    return scores.argmax(0)[tuple(slice(n) for n in volume.shape)].astype(np.uint8)


def dice(pred, gt, seen):
    values = []
    for k in range(1, seen+1):
        a, b = pred == k, gt == k
        den = int(a.sum() + b.sum())
        values.append(200. * (a & b).sum()/den if den else np.nan)
    return values


def report(rows, initial):
    def mean(values):
        valid = [x for x in values if x is not None and np.isfinite(x)]
        return float(np.mean(valid)) if valid else None
    scores = [mean(col) for col in zip(*rows)]
    return {"DSC_percent": dict(zip(ORGANS, scores)), "Old": mean(scores[:initial]),
            "New": mean(scores[initial:]), "All": mean(scores)}

