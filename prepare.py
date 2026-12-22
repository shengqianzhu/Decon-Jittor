"""Convert CT pairs to model space once, before any incremental step."""
import argparse
import json
from pathlib import Path
import numpy as np
from dataset.dataset_incremental import preprocess, split_pairs
from utils.config import config


def prepare(root, output, cfg):
    parts = split_pairs(root, cfg["seed"])
    output.mkdir(parents=True, exist_ok=False)
    info = dict(dataset=cfg["dataset"], labels=cfg["labels"], train=[], test=[], sources={})
    for split, pairs in parts.items():
        for i, (image, label) in enumerate(pairs):
            x, y = preprocess(image, label, cfg["labels"])
            key = f"{split}_{i:04d}"
            np.save(output/(key+"_x.npy"), x)
            np.save(output/(key+"_y.npy"), y)
            info[split].append(key)
            info["sources"][key] = [str(image), str(label)]
            print(key, x.shape, np.unique(y), flush=True)
    (output/"manifest.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    prepare(args.root, args.output, config(args.config))

