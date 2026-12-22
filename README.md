# Decon-Jittor

**[Deconstructing Supervision: Rethinking Learning Signals in Class Incremental Medical Image Segmentation](https://doi.org/10.1145/3767308.3835613)** · ACM Multimedia 2026

This research implementation trains a 3D Swin UNETR on eight incremental abdominal CT classes. It combines region-wise supervision deconfusion (RWSD), prototype-guided feature rectification (PGFR) and conflict-masked knowledge distillation.

## Implementation scope

The five custom losses are based on the authors' PyTorch file `CL_area/utils/loss_AREA.py`. The supplied training entry point targets 2D segmentation. The medical backbone, data pipeline, incremental training and evaluation here were reconstructed from the paper. The project uses Jittor, NumPy, NiBabel and SciPy. The original medical experiment checkpoints and split IDs are not included. Paper scores have not been reproduced.

| Component | Location |
| --- | --- |
| BTCV and WORD settings | [configs](configs/) |
| CT resampling and supervision by step | [dataset](dataset/dataset_incremental.py) |
| 3D shifted windows, relative position bias and patch merging | [Swin encoder](networks/swin_transformer.py) |
| Residual skip connections, decoder and classifier | [Swin UNETR](networks/swin_unetr.py) |
| RWSD, masked KD and PGFR | [losses](utils/losses.py), [prototypes](utils/prototypes.py) |
| Class schedules and weight transfer | [incremental](utils/incremental.py) |
| Sliding windows and organ Dice | [metrics](utils/metrics.py) |

## Setup and checks

Suggested environment: Linux x86-64, Python 3.10, G++, and CUDA for full training. Jittor compiles native code on first import. Run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m tests.smoke
python -m tests.two_steps
```

The first test suite checks synthetic NIfTI volumes, class masking, splits and sliding windows. The second checks the four regions, both PGFR anchors and an SGD update. The third trains two tiny synthetic stages and evaluates a reloaded checkpoint. The last two require a working Jittor runtime. They are provided for native verification and have not been validated on a native Jittor installation in this release.

## Prepare data

Obtain labelled [BTCV](https://www.synapse.org/Synapse:syn3193805) and [WORD](https://github.com/HiLab-git/WORD) scans under their respective terms. For each dataset, supply a UTF-8 `pairs.tsv` in its own root. Each row has an image path and aligned integer label path, separated by a literal tab, with no header. Paths resolve relative to the TSV folder.

```text
imagesTr/img0001.nii.gz	labelsTr/label0001.nii.gz
imagesTr/img0002.nii.gz	labelsTr/label0002.nii.gz
```

Use one volume per subject. With a single manifest, the sorted pairs are shuffled using the YAML seed and split 80/20. For predefined patient splits, supply `train.tsv` and `test.tsv` in place of `pairs.tsv`. The paper uses 24/6 BTCV scans and 96/24 WORD scans. The code checks duplicate paths. Ensure that different files from one patient do not cross splits.

| Class order | Spleen | R. kidney | L. kidney | Gallbladder | Esophagus | Pancreas | Liver | Stomach |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BTCV raw ID | 1 | 2 | 3 | 4 | 5 | 11 | 6 | 7 |
| WORD raw ID | 2 | 4 | 3 | 6 | 7 | 8 | 1 | 5 |
| Model ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |

Check your label convention before preprocessing. Reference mappings are available in [MONAI BTCV](https://github.com/Project-MONAI/tutorials/blob/main/auto3dseg/tasks/btcv/README.md) and [MONAI VISTA data lists](https://github.com/Project-MONAI/VISTA/blob/main/vista3d/data/make_datalists.py). Other labels become background. Inputs must be aligned, single-channel 3D volumes. CT values are clipped to [-175, 250] HU, scaled to [0, 1] and resampled in RAS orientation to 1 × 1 × 3 mm. Cache arrays use Z,Y,X order. The local manifest records source paths. Keep caches and manifests private.

```bash
python prepare.py --config configs/btcv.yaml --root /data/BTCV --output cache/btcv
python prepare.py --config configs/word.yaml --root /data/WORD --output cache/word
```

## Train and evaluate

Each run trains all steps in order. Use new output directories for preparation and training to protect existing results. CUDA is the default. Add `--cpu` for small debugging runs.

```bash
bash scripts/train_btcv.sh --data cache/btcv --protocol 4-4 --output runs/btcv44
python evaluate.py --data cache/btcv --checkpoint runs/btcv44/step_1.pkl

bash scripts/train_word.sh --data cache/word --protocol 4-2 --output runs/word42
python evaluate.py --data cache/word --checkpoint runs/word42/step_2.pkl
```

The shell scripts forward flags to `python train.py --config configs/<dataset>.yaml`. Only load trusted checkpoints. Keep the same prepared cache for evaluation.

| Protocol | Cumulative foreground classes | Final checkpoint |
| --- | --- | --- |
| 4-4 | 4 → 8 | step_1.pkl |
| 4-2 | 4 → 6 → 8 | step_2.pkl |
| 4-1 | 4 → 5 → 6 → 7 → 8 | step_4.pkl |
| 7-1 | 7 → 8 | step_1.pkl |
| 2-2 | 2 → 4 → 6 → 8 | step_3.pkl |

The initial stage optimizes cross-entropy. Each subsequent stage freezes the preceding model, copies its backbone, background and old classifier rows, and initializes new rows independently. Old and future GT classes are masked to background. The optimizer is reset each stage. Evaluating a checkpoint uses 50% overlapping windows and averages logits by location before argmax equivalently via their sum. Dice is reported in percent, first averaged per organ across cases and then across organs. Empty/empty pairs are excluded. Old covers the initial classes, New covers all later classes seen so far. Undefined averages are JSON null.

## Loss conventions and reconstruction choices

| Current label | Previous prediction | Training signal |
| --- | --- | --- |
| New | Background | CCB against background and other new channels |
| Background | Old | OCB against background and other old channels |
| Background | Background | BGP against all foreground channels |
| New | Old | Exclude from KD and apply PGFR |

RWSD uses the mean softplus of the strongest competitor logit minus the target logit in each region. Empty regions contribute zero. Masked KD aggregates the student background and new channels and preserves the original reduction over all voxels and teacher channels.

PGFR defaults to Eq. (7), anchoring on the current feature. Pass `--source-anchor` to use the old feature as the positive-distance anchor, matching the supplied loss file. Prototypes are differentiable batch means of the last full-resolution decoder features. Features and prototypes are L2-normalized before distance evaluation.

The paper specifies SGD with momentum 0.9, learning rate 0.01, two 96³ patches per batch and 100/50 epochs for BTCV/WORD. These settings apply per step. The split seed, one random crop per volume per epoch, Swin widths/depths, decoder details and equal loss coefficients are reconstruction choices. Margin 0.3 follows the supplied class default. Tune the YAML values for your experiment. Full-resolution teacher and student passes require substantial memory. Use a smaller width divisible by the first head count and cubic patches divisible by 32 for development.

