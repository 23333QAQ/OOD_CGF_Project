# OOD Detection — Step 1: Reproducible Baselines

Course Project: **Consistency-Guided Fusion of Energy and Feature Distance for Out-of-Distribution Detection**

This first-step starter is **not** the proposed new method yet. It trains a CIFAR-10 classifier and measures three established baselines: maximum softmax probability (MSP), logit energy, and feature-space kNN. It also records the protocol used so the proposed method can later be compared fairly.

## Setup

Python 3.10+ is recommended. A CUDA GPU is helpful for full training.

```bash
cd OOD_step1_baselines
python -m pip install -r requirements.txt
```

The scripts use `torchvision` to download CIFAR-10, CIFAR-100 and SVHN automatically on first use. A network connection and adequate local disk space are needed.

## First: a quick smoke test (NOT valid research results)

```bash
python -m unittest discover -s tests -v

python train.py --epochs 1 --train-limit 512 --val-limit 128 \
  --checkpoint outputs/smoke.pt

python evaluate.py --checkpoint outputs/smoke.pt \
  --eval-limit 128 --bank-size 256 --knn-k 5 \
  --output outputs/smoke_results.csv
```

This only checks that dataset loading, training, score extraction, kNN, and CSV output work. Do **not** report smoke-test metrics as final experimental findings.

## Then: initial full experiment

```bash
python train.py --epochs 60 --batch-size 128 --seed 42 \
  --checkpoint outputs/resnet18_cifar10_seed42.pt

python evaluate.py \
  --checkpoint outputs/resnet18_cifar10_seed42.pt \
  --bank-size 5000 --knn-k 50 \
  --output outputs/baselines_seed42.csv
```

`--bank-size 5000` speeds up development by sampling 5,000 vectors from the *CIFAR-10 training split*; it is an approximate kNN baseline. For the full training reference bank, change this to `--bank-size 45000`. Do not compare results from different bank sizes as though the methods were identical.

For additional training seeds, repeat **both** commands using seeds 43 and 44, with matching checkpoint filenames.

### Fixed protocol

- ID model: ResNet-18, trained from scratch on CIFAR-10 labels, with a CIFAR-compatible stem.
- Model selection: 45,000 CIFAR-10 training images, 5,000 held-out CIFAR-10 validation images.
- Evaluation ID: CIFAR-10 official test split.
- Evaluation OOD: CIFAR-100 official test and SVHN official test.
- Memory bank: a seeded subset of ID **training** images, not validation/test examples.
- All methods share the same checkpoint, preprocessing, ID test samples, and OOD test samples.
- All three scores increase with ID-likeness: `max softmax`, `logsumexp(logits)`, and `cosine similarity to kth closest train embedding`.
- AUROC: ID is the positive class. FPR95: proportion of OOD samples incorrectly accepted at a threshold accepting approximately 95% of ID.
- No OOD test samples are used for parameter selection.

### Results: interpret carefully

The output CSV contains **real computed metrics only after you run the commands**. The CSV is *not* prefilled with speculative results.

Metrics can be sensitive to the ID classifier's accuracy, training recipe, kNN bank size, nearest-neighbor index, and the FPR95 quantile convention. The minimal training recipe is a course-project baseline, **not** a claimed exact reproduction of OpenOOD or the original papers.

### Planned next step

Implement and evaluate:
1. Fixed-weight Energy + kNN fusion.
2. Augmentation-averaged score baseline (to compare against established augmentation methods).
3. Prediction-consistency-based dynamic weighting.
4. Ablations on the gating term, normalization, and augmentation strength.

Avoid claiming that combining feature and logit scores or using augmentations is novel: both ideas have prior art, including **ViM (CVPR 2022)** and **CoVer (NeurIPS 2024)**.

See `papers.md` for the initial reading list.
