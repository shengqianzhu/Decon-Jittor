import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import nibabel as nib
from prepare import prepare
from dataset.dataset_incremental import load, patch, manifest, split_pairs
from utils.incremental import schedule, PROTOCOLS
from utils.config import config
from utils.metrics import sliding_window, dice, report


class PipelineTest(unittest.TestCase):
    def test_steps(self):
        self.assertEqual([schedule(p) for p in PROTOCOLS],
                         [[4,8], [4,6,8], [4,5,6,7,8], [7,8], [2,4,6,8]])
        x = np.zeros((3,3,3), np.float32)
        y = np.arange(27).reshape(x.shape) % 9
        _, masked = patch(x, y, 4, 4, 6, np.random.default_rng(2))
        self.assertEqual(set(np.unique(masked)), {0,5,6})

    def test_overlap(self):
        v = np.random.default_rng(3).random((9,3,7)).astype(np.float32)
        pred = sliding_window(v, 4, 2, lambda x: np.concatenate([1-x, x], axis=1))
        np.testing.assert_array_equal(pred, v > .5)
        scores = report([dice(pred, pred, 2)], 1)
        self.assertEqual(scores["Old"], 100)
        self.assertIsNone(scores["New"])

    def test_data(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("btcv", "word"):
                cfg = config(Path(__file__).resolve().parents[1]/"configs"/(name+".yaml"))
                lines = []
                for i in range(5):
                    mask = np.array(cfg["labels"], np.int16).reshape(2,2,2)
                    image = np.where(mask == mask.min(), -200, 300).astype(np.float32)
                    for kind, vol in [("x", image), ("y", mask)]:
                        nib.save(nib.Nifti1Image(vol, np.diag([-1.,1.,3.,1.])), root/f"{kind}{i}.nii.gz")
                    lines.append(f"x{i}.nii.gz\ty{i}.nii.gz")
                (root/"pairs.tsv").write_text("\n".join(lines))
                prepare(root, root/name, cfg)
                info = manifest(root/name, cfg)
                self.assertEqual((len(info["train"]), len(info["test"])), (4,1))
                x, y = load(root/name, info["train"][0])
                self.assertEqual(set(np.unique(x)), {0,1})
                np.testing.assert_array_equal(y, np.arange(1,9).reshape(2,2,2)[::-1].T)
                del x, y
                (root/"pairs.tsv").write_text("\n".join(lines + lines))
                with self.assertRaises(ValueError):
                    split_pairs(root, 1)

