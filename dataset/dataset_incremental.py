"""Prepare aligned CT volumes, preserve split IDs and mask unseen labels."""
from pathlib import Path
import json
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to


def preprocess(image, label, mapping):
    img, lab = (nib.as_closest_canonical(nib.load(str(p))) for p in (image, label))
    if len(img.shape) != 3 or img.shape != lab.shape or not np.allclose(img.affine, lab.affine, atol=1e-3):
        raise ValueError(f"Expected aligned 3D NIfTI pair: {image}, {label}")
    x = img.get_fdata(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"Invalid intensity in {image}")
    x = (np.clip(x, -175, 250) + 175) / 425
    spacing = np.array([1., 1., 3.])
    zoom = nib.affines.voxel_sizes(img.affine)
    affine = img.affine.copy()
    affine[:3, :3] *= spacing / zoom
    shape = np.rint((np.array(img.shape)-1)*zoom/spacing).astype(int)+1
    grid = (tuple(shape), affine)
    src = nib.Nifti1Image(x, img.affine)
    x = resample_from_to(src, grid, order=1, mode="nearest").get_fdata(dtype=np.float32)
    y = resample_from_to(lab, grid, order=0, mode="nearest").get_fdata(dtype=np.float32)
    if not np.isfinite(y).all() or not np.array_equal(y, y.round()):
        raise ValueError(f"Invalid labels in {label}")
    target = np.zeros(y.shape, np.uint8)
    for i, raw in enumerate(mapping, 1):
        target[y == raw] = i
    return x.transpose(2,1,0).copy(), target.transpose(2,1,0).copy()


def split_pairs(root, seed):
    # Each line is an image path and a mask path relative to the data root.
    def read(name):
        entries = []
        for line in (root/name).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            a, b = line.split("\t")
            entries.append(((root/a).resolve(), (root/b).resolve()))
        return entries

    if (root/"pairs.tsv").exists():
        if any((root/f).exists() for f in ("train.tsv", "test.tsv")):
            raise ValueError("Use either pairs.tsv or explicit train/test manifests")
        pairs = sorted(read("pairs.tsv"))
        np.random.default_rng(seed).shuffle(pairs)
        cut = round(.8*len(pairs))
        parts = dict(train=pairs[:cut], test=pairs[cut:])
    else:
        parts = dict(train=read("train.tsv"), test=read("test.tsv"))
    rows = parts["train"] + parts["test"]
    if not all(parts.values()) or any(len(set(col)) != len(rows) for col in zip(*rows)):
        raise ValueError("Empty split or repeated image/label path")
    return parts


def manifest(root, cfg):
    info = json.loads((root/"manifest.json").read_text(encoding="utf8"))
    if info["dataset"] != cfg["dataset"] or info["labels"] != cfg["labels"]:
        raise ValueError("Prepared dataset and config do not match")
    return info


def load(root, key):
    return tuple(np.load(root/(key+suffix), mmap_mode="r") for suffix in ("_x.npy", "_y.npy"))


def patch(x, y, side, old, seen, rng):
    start = [int(rng.integers(max(1, n-side+1))) for n in x.shape]
    sl = tuple(slice(a, a+side) for a in start)
    pad = [(0, side-n) for n in x[sl].shape]
    image = np.pad(x[sl], pad)
    mask = np.pad(y[sl], pad)
    mask[(mask <= old) | (mask > seen)] = 0
    return image, mask.astype(np.int32)


def batches(root, keys, cfg, old, seen, rng):
    order = rng.permutation(keys)
    batch = cfg["batch_size"]
    for i in range(0, len(order), batch):
        samples = [patch(*load(root, k), cfg["patch"], old, seen, rng)
                   for k in order[i:i+batch]]
        images, labels = zip(*samples)
        yield np.stack(images)[:, None], np.stack(labels)

