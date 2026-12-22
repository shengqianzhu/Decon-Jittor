"""Small end-to-end run, including disk checkpoints and sliding-window prediction."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import json
import yaml
import numpy as np
from utils.config import config
import train
import evaluate


def main():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        cfg = config(Path(__file__).resolve().parents[1]/"configs"/"btcv.yaml")
        cfg.update(epochs=1, patch=32, batch_size=1,
                   model=dict(width=3, depths=[2,1,1,1], heads=[1,2,4,8], window=3))
        (root/"small.yaml").write_text(yaml.safe_dump(cfg))
        rng = np.random.default_rng(7)
        for case in ("a", "b"):
            np.save(root/(case+"_x.npy"), rng.random((32,32,32)).astype(np.float32))
            np.save(root/(case+"_y.npy"), rng.integers(0,9,(32,32,32),dtype=np.uint8))
        info = dict(dataset="btcv", labels=cfg["labels"], train=["a"], test=["b"])
        (root/"manifest.json").write_text(json.dumps(info))
        with patch.object(sys, "argv", ["train.py", "--cpu", "--data", str(root),
                                        "--output", str(root/"out"), "--config", str(root/"small.yaml")]):
            train.main()
        with patch.object(sys, "argv", ["evaluate.py", "--cpu", "--data", str(root),
                                        "--checkpoint", str(root/"out"/"step_1.pkl")]):
            evaluate.main()


if __name__ == "__main__":
    main()

