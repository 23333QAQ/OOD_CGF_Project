"""CGF V3 evaluation: Tail-Aligned Log-ECDF Fusion with Two-View Feature Reuse.

Key improvements over CGF V1/V2 (while preserving all V1/V2 baselines and strict
ID-validation-only calibration):
1. Zero-extra-forward-pass two-view kNN (kNN_TTA): reuses the augmented view's
   penultimate features that V1/V2 previously discarded.
2. Feature cosine consistency (FeatConsistency): measures representation
   stability cos(f(x), f(T(x))) in addition to softmax JS consistency, avoiding
   softmax overconfidence saturation.
3. Tail-aligned Log-ECDF calibration (Fisher's p-value combination): maps each
   detector score s to log(F_ID,val(s)) <= 0 using Laplace-smoothed ID-val
   empirical CDF. This aligns skewed score tails (left-skewed kNN vs symmetric
   Energy) and prevents overconfident OOD samples from masking kNN alarms.
4. Non-diluting CGF V3 fusion: keeps feature-space kNN at full strength instead
   of subtracting weight from kNN in a convex combination, adding Energy_TTA as
   an asymmetric tail veto (both fixed Fisher weights and inconsistency-gated).

Protocol notice:
- All score and ECDF calibrations use held-out CIFAR-10 ID validation data only.
- CIFAR-100, SVHN, and DTD were previously inspected during V1/V2/V3 design and
  should be treated as development/exploratory benchmarks for V3.
- Use untouched datasets (e.g., --ood fashionmnist or new benchmarks) for
  confirmatory evaluation of V3.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, SVHN, DTD, FashionMNIST

from ood_core import (
    CIFARResNet18,
    device_from_arg,
    get_transforms,
    ood_metrics,
    set_seed,
    split_cifar10_indices,
)

ALPHA_CAP = 0.5

METHODS = [
    # Classical & TTA baselines
    "MSP",
    "Energy",
    "kNN",
    "MSP_TTA",
    "Energy_TTA",
    "kNN_TTA",
    # Previous CGF versions & matched controls
    "FixedFusion",
    "CGF_V1",
    "CGF_V2",
    "FixedRankMatched",
    "FixedRankTTA",
    "FixedRankTTA_Full",
    # Standalone stability scores
    "Consistency_JS",
    "Consistency_Feat",
    # CGF V3 (single-view kNN ablations for direct comparison with V2/FixedRankTTA)
    "CGF_V3_Fisher_1vK",
    "CGF_V3_InconsistencyGate_1vK",
    # CGF V3 (full two-view kNN_TTA + Energy_TTA, same 2 forward passes)
    "CGF_V3_Fisher_Equal",
    "CGF_V3_Fisher",
    "CGF_V3_InconsistencyGate",
    "CGF_V3_FeatGate",
]


def make_loader(dataset, batch_size, num_workers, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )


def make_aug_transform():
    """A single crop-only stochastic view; avoids horizontally flipping SVHN digits."""
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616),
        ),
    ])


def js_consistency(logits_a, logits_b, eps=1e-8):
    """Per-image softmax JS consistency in [0, 1]; 1 means identical."""
    p = torch.softmax(logits_a, dim=1).clamp_min(eps)
    q = torch.softmax(logits_b, dim=1).clamp_min(eps)
    m = 0.5 * (p + q)
    js = 0.5 * (
        (p * (p.log() - m.log())).sum(dim=1)
        + (q * (q.log() - m.log())).sum(dim=1)
    )
    return (1.0 - js / np.log(2.0)).clamp(0.0, 1.0)


def feature_consistency(feat_a, feat_b):
    """Cosine similarity between L2-normalized original and augmented features."""
    return (feat_a * feat_b).sum(dim=1).clamp(-1.0, 1.0)


@torch.inference_mode()
def extract_bank(model, loader, device):
    features = []
    for images, _ in loader:
        _, feats = model(images.to(device), return_features=True)
        features.append(feats.cpu())
    if not features:
        raise ValueError("Feature bank is empty.")
    return torch.cat(features, dim=0)


@torch.inference_mode()
def knn_scores(query_features, bank_features, k, device, chunk_size=256):
    if not 1 <= k <= len(bank_features):
        raise ValueError(f"k must be between 1 and bank size ({len(bank_features)}).")
    bank = bank_features.to(device).T.contiguous()
    outputs = []
    for start in range(0, len(query_features), chunk_size):
        query = query_features[start:start + chunk_size].to(device)
        similarities = query @ bank
        outputs.append(similarities.topk(k, dim=1).values[:, -1].cpu())
    return torch.cat(outputs).numpy()


@torch.inference_mode()
def extract_paired_v3(model, original_loader, augmented_loader, device):
    """Extract logits, features, and stability from both views (2 forward passes)."""
    result = {
        "MSP": [],
        "Energy": [],
        "MSP_TTA": [],
        "Energy_TTA": [],
        "features": [],
        "aug_features": [],
        "tta_features": [],
        "Consistency_JS": [],
        "Consistency_Feat": [],
    }
    if len(original_loader) != len(augmented_loader):
        raise ValueError("Original and augmented loaders differ in length.")
    correct = total = 0

    for (images, labels), (aug_images, aug_labels) in zip(
        original_loader, augmented_loader
    ):
        if not torch.equal(labels, aug_labels):
            raise RuntimeError("Original and augmented loaders are not aligned.")

        # Same 2 forward passes as V1/V2, now keeping aug_features as well.
        logits, features = model(images.to(device), return_features=True)
        aug_logits, aug_features = model(aug_images.to(device), return_features=True)
        tta_features = F.normalize(0.5 * (features + aug_features), p=2, dim=1)

        msp_orig = torch.softmax(logits, dim=1).max(dim=1).values
        msp_aug = torch.softmax(aug_logits, dim=1).max(dim=1).values
        energy_orig = torch.logsumexp(logits, dim=1)
        energy_aug = torch.logsumexp(aug_logits, dim=1)

        result["MSP"].append(msp_orig.cpu())
        result["Energy"].append(energy_orig.cpu())
        result["MSP_TTA"].append((0.5 * (msp_orig + msp_aug)).cpu())
        result["Energy_TTA"].append((0.5 * (energy_orig + energy_aug)).cpu())
        result["features"].append(features.cpu())
        result["aug_features"].append(aug_features.cpu())
        result["tta_features"].append(tta_features.cpu())
        result["Consistency_JS"].append(js_consistency(logits, aug_logits).cpu())
        result["Consistency_Feat"].append(
            feature_consistency(features, aug_features).cpu()
        )

        correct += int((logits.argmax(dim=1).cpu() == labels).sum())
        total += int(labels.shape[0])

    if total == 0:
        raise ValueError("Evaluation dataset is empty.")

    return {
        "MSP": torch.cat(result["MSP"]).numpy(),
        "Energy": torch.cat(result["Energy"]).numpy(),
        "MSP_TTA": torch.cat(result["MSP_TTA"]).numpy(),
        "Energy_TTA": torch.cat(result["Energy_TTA"]).numpy(),
        "features": torch.cat(result["features"]),
        "aug_features": torch.cat(result["aug_features"]),
        "tta_features": torch.cat(result["tta_features"]),
        "Consistency_JS": torch.cat(result["Consistency_JS"]).numpy(),
        "Consistency_Feat": torch.cat(result["Consistency_Feat"]).numpy(),
        "accuracy": correct / total,
    }


def fit_standardizer(values):
    """Fit z-score calibration on ID validation scores only."""
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    if not np.isfinite(std) or std < 1e-8:
        std = 1.0
    return mean, std


def standardize(values, calibration):
    mean, std = calibration
    return (np.asarray(values, dtype=np.float64) - mean) / std


def empirical_midrank(values, reference, laplace=False):
    """ID-validation empirical CDF; laplace=True keeps outputs strictly in (0, 1)."""
    values = np.asarray(values, dtype=np.float64)
    reference = np.sort(np.asarray(reference, dtype=np.float64))
    if reference.ndim != 1 or reference.size == 0:
        raise ValueError("Rank reference must be a nonempty 1D array.")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite values encountered during ECDF calibration.")
    left = np.searchsorted(reference, values, side="left")
    right = np.searchsorted(reference, values, side="right")
    if laplace:
        return (left + right + 1.0) / (2.0 * (reference.size + 1.0))
    return (left + right) / (2.0 * reference.size)


def fit_calibrators(val_scores):
    """Fit all z-score and ECDF calibrators exclusively on held-out ID validation."""
    z_keys = ("Energy", "Energy_TTA", "kNN", "kNN_TTA")
    ecdf_keys = (
        "Energy",
        "Energy_TTA",
        "kNN",
        "kNN_TTA",
        "Consistency_JS",
        "Consistency_Feat",
    )
    z_cal = {k: fit_standardizer(val_scores[k]) for k in z_keys}
    ecdf_ref = {
        k: np.sort(np.asarray(val_scores[k], dtype=np.float64))
        for k in ecdf_keys
    }
    js_rank = empirical_midrank(val_scores["Consistency_JS"], ecdf_ref["Consistency_JS"])
    return {
        "z": z_cal,
        "ecdf": ecdf_ref,
        "rank_mean": float((ALPHA_CAP * js_rank).mean()),
    }


def add_v3_scores(scores, cal, alpha_fixed=0.5, energy_weight=0.5):
    """Compute V1, V2, TTA controls, and CGF V3 scores using ID-val calibrators."""
    z_e = standardize(scores["Energy"], cal["z"]["Energy"])
    z_et = standardize(scores["Energy_TTA"], cal["z"]["Energy_TTA"])
    z_k = standardize(scores["kNN"], cal["z"]["kNN"])
    z_kt = standardize(scores["kNN_TTA"], cal["z"]["kNN_TTA"])

    c_js = np.asarray(scores["Consistency_JS"], dtype=np.float64)
    r_js = empirical_midrank(c_js, cal["ecdf"]["Consistency_JS"], laplace=False)
    r_js_s = empirical_midrank(c_js, cal["ecdf"]["Consistency_JS"], laplace=True)
    r_feat_s = empirical_midrank(
        scores["Consistency_Feat"], cal["ecdf"]["Consistency_Feat"], laplace=True
    )

    # Laplace-smoothed ECDF p-values in (0, 1) -> log-p-values <= 0
    u_et = empirical_midrank(scores["Energy_TTA"], cal["ecdf"]["Energy_TTA"], laplace=True)
    u_k = empirical_midrank(scores["kNN"], cal["ecdf"]["kNN"], laplace=True)
    u_kt = empirical_midrank(scores["kNN_TTA"], cal["ecdf"]["kNN_TTA"], laplace=True)

    log_et = np.log(u_et)
    log_k = np.log(u_k)
    log_kt = np.log(u_kt)

    # Previous baselines & controls
    a_rank_fixed = cal["rank_mean"]
    a_v2 = ALPHA_CAP * r_js
    scores["FixedFusion"] = alpha_fixed * z_e + (1.0 - alpha_fixed) * z_k
    scores["CGF_V1"] = c_js * z_e + (1.0 - c_js) * z_k
    scores["CGF_V2"] = a_v2 * z_e + (1.0 - a_v2) * z_k
    scores["FixedRankMatched"] = a_rank_fixed * z_e + (1.0 - a_rank_fixed) * z_k
    scores["FixedRankTTA"] = a_rank_fixed * z_et + (1.0 - a_rank_fixed) * z_k
    scores["FixedRankTTA_Full"] = a_rank_fixed * z_et + (1.0 - a_rank_fixed) * z_kt

    # CGF V3 (single-view kNN ablations)
    scores["CGF_V3_Fisher_1vK"] = log_k + energy_weight * log_et
    scores["CGF_V3_InconsistencyGate_1vK"] = (
        log_k + energy_weight * (1.0 - r_js_s) * log_et
    )

    # CGF V3 (full two-view kNN_TTA + Energy_TTA, non-diluting Log-ECDF fusion)
    scores["CGF_V3_Fisher_Equal"] = log_kt + log_et
    scores["CGF_V3_Fisher"] = log_kt + energy_weight * log_et
    scores["CGF_V3_InconsistencyGate"] = (
        log_kt + energy_weight * (1.0 - r_js_s) * log_et
    )
    scores["CGF_V3_FeatGate"] = (
        log_kt + energy_weight * (1.0 - r_feat_s) * log_et
    )


def to_rgb(image):
    return image.convert("RGB")


def resized_rgb_transform(base_transform):
    return transforms.Compose([
        transforms.Lambda(to_rgb),
        transforms.Resize((32, 32)),
        *base_transform.transforms,
    ])


def build_ood_pair(name, root, eval_tf, aug_tf):
    if name == "cifar100":
        return (
            CIFAR100(root, train=False, download=True, transform=eval_tf),
            CIFAR100(root, train=False, download=True, transform=aug_tf),
        )
    if name == "svhn":
        return (
            SVHN(root, split="test", download=True, transform=eval_tf),
            SVHN(root, split="test", download=True, transform=aug_tf),
        )
    original_tf = resized_rgb_transform(eval_tf)
    augmented_tf = resized_rgb_transform(aug_tf)
    if name == "dtd":
        return (
            DTD(root, split="test", partition=1, download=True, transform=original_tf),
            DTD(root, split="test", partition=1, download=True, transform=augmented_tf),
        )
    if name == "fashionmnist":
        return (
            FashionMNIST(root, train=False, download=True, transform=original_tf),
            FashionMNIST(root, train=False, download=True, transform=augmented_tf),
        )
    raise ValueError(f"Unsupported OOD dataset: {name}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CGF V3 (Log-ECDF Tail-Aligned Fusion + Two-View kNN_TTA)."
    )
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--checkpoint", default="./outputs/01_checkpoints/resnet18_cifar10_seed42.pt")
    parser.add_argument("--output", required=True, help="Output CSV path (will not overwrite).")
    parser.add_argument(
        "--ood",
        nargs="+",
        choices=["cifar100", "svhn", "dtd", "fashionmnist"],
        default=["cifar100", "svhn", "dtd", "fashionmnist"],
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bank-size", type=int, default=45000)
    parser.add_argument("--knn-k", type=int, default=50)
    parser.add_argument("--alpha-fixed", type=float, default=0.5)
    parser.add_argument(
        "--energy-weight",
        type=float,
        default=0.5,
        help="Asymmetric Energy tail weight in CGF V3 (default 0.5).",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    out_path = Path(args.output)
    if out_path.exists():
        parser.error("Output already exists. Use a new --output path.")

    device = device_from_arg(args.device)
    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")

    seed = int(checkpoint["seed"] if args.seed is None else args.seed)
    if seed != int(checkpoint["seed"]):
        raise ValueError("Evaluation seed must match the checkpoint's training split.")
    set_seed(seed)

    model = CIFARResNet18().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    eval_tf = get_transforms(training=False)
    aug_tf = make_aug_transform()
    train_indices, val_indices = split_cifar10_indices(seed)
    train_indices = train_indices[:int(checkpoint["train_size"])]
    rng = np.random.default_rng(seed + 123)
    bank_indices = rng.choice(
        train_indices,
        size=min(args.bank_size, len(train_indices)),
        replace=False,
    )

    bank_dataset = CIFAR10(args.data_root, train=True, download=True, transform=eval_tf)
    bank_loader = make_loader(
        Subset(bank_dataset, list(map(int, bank_indices))),
        args.batch_size,
        args.num_workers,
        device,
    )
    print(f"Extracting ID feature bank ({len(bank_indices)} images) ...")
    bank_features = extract_bank(model, bank_loader, device)

    # Fit calibrators on held-out ID validation data only
    val_orig = CIFAR10(args.data_root, train=True, download=True, transform=eval_tf)
    val_aug = CIFAR10(args.data_root, train=True, download=True, transform=aug_tf)
    val_scores = extract_paired_v3(
        model,
        make_loader(Subset(val_orig, list(map(int, val_indices))), args.batch_size, args.num_workers, device),
        make_loader(Subset(val_aug, list(map(int, val_indices))), args.batch_size, args.num_workers, device),
        device,
    )
    val_scores["kNN"] = knn_scores(val_scores["features"], bank_features, args.knn_k, device)
    val_scores["kNN_TTA"] = knn_scores(val_scores["tta_features"], bank_features, args.knn_k, device)
    cal = fit_calibrators(val_scores)

    # ID test set
    limit = args.eval_limit
    id_orig = CIFAR10(args.data_root, train=False, download=True, transform=eval_tf)
    id_aug = CIFAR10(args.data_root, train=False, download=True, transform=aug_tf)
    if limit:
        id_orig = Subset(id_orig, range(min(len(id_orig), limit)))
        id_aug = Subset(id_aug, range(min(len(id_aug), limit)))
    id_scores = extract_paired_v3(
        model,
        make_loader(id_orig, args.batch_size, args.num_workers, device),
        make_loader(id_aug, args.batch_size, args.num_workers, device),
        device,
    )
    id_scores["kNN"] = knn_scores(id_scores["features"], bank_features, args.knn_k, device)
    id_scores["kNN_TTA"] = knn_scores(id_scores["tta_features"], bank_features, args.knn_k, device)
    add_v3_scores(id_scores, cal, args.alpha_fixed, args.energy_weight)

    dataset_names = {
        "cifar100": "OOD_CIFAR100",
        "svhn": "OOD_SVHN",
        "dtd": "OOD_DTD",
        "fashionmnist": "OOD_FashionMNIST",
    }

    rows = []
    for dataset_key in args.ood:
        dataset_name = dataset_names[dataset_key]
        print(f"Evaluating {dataset_name} ...")
        original_ds, augmented_ds = build_ood_pair(dataset_key, args.data_root, eval_tf, aug_tf)
        if limit:
            n = min(len(original_ds), limit)
            original_ds = Subset(original_ds, range(n))
            augmented_ds = Subset(augmented_ds, range(n))

        ood_scores = extract_paired_v3(
            model,
            make_loader(original_ds, args.batch_size, args.num_workers, device),
            make_loader(augmented_ds, args.batch_size, args.num_workers, device),
            device,
        )
        ood_scores["kNN"] = knn_scores(ood_scores["features"], bank_features, args.knn_k, device)
        ood_scores["kNN_TTA"] = knn_scores(ood_scores["tta_features"], bank_features, args.knn_k, device)
        add_v3_scores(ood_scores, cal, args.alpha_fixed, args.energy_weight)

        for method in METHODS:
            m = ood_metrics(id_scores[method], ood_scores[method])
            rows.append({
                "OOD_dataset": dataset_name,
                "method": method,
                "AUROC": round(m["AUROC"], 6),
                "FPR95": round(m["FPR95"], 6),
                "ID_accuracy": round(id_scores["accuracy"], 6),
                "ID_n": len(id_scores[method]),
                "OOD_n": len(ood_scores[method]),
                "bank_n": len(bank_features),
                "knn_k": args.knn_k,
                "energy_weight": args.energy_weight,
                "protocol": (
                    "confirmatory_untouched"
                    if dataset_key == "fashionmnist"
                    else "exploratory_dev"
                ),
                "seed": seed,
            })
            print(f"{dataset_name:17s} {method:28s} AUROC={m['AUROC']:.4f} FPR95={m['FPR95']:.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"ID test accuracy: {id_scores['accuracy']:.2%}")
    print(f"Saved CGF V3 results to {out_path}")


if __name__ == "__main__":
    main()
