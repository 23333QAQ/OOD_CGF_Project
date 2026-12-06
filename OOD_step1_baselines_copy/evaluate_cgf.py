"""Evaluate MSP, Energy, kNN, Fixed Fusion, and CGF on CIFAR OOD benchmarks.

CGF uses Jensen-Shannon prediction consistency between an original image and
one stochastic augmentation. Score normalization is calibrated on the held-out
CIFAR-10 validation split only; OOD test data is never used for calibration.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, SVHN

from ood_core import (
    CIFARResNet18,
    device_from_arg,
    get_transforms,
    ood_metrics,
    set_seed,
    split_cifar10_indices,
)


def make_loader(dataset, batch_size, num_workers, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )


def make_aug_transform():
    """A mild stochastic view; uses the same crop/flip policy as training."""
    return transforms.Compose([
        # Crop-only augmentation avoids horizontally flipping SVHN digits.
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616),
        ),
    ])


def js_consistency(logits_a, logits_b, eps=1e-8):
    """Return per-image consistency in [0, 1]; 1 means identical distributions."""
    p = torch.softmax(logits_a, dim=1).clamp_min(eps)
    q = torch.softmax(logits_b, dim=1).clamp_min(eps)
    m = 0.5 * (p + q)
    js = 0.5 * (
        (p * (p.log() - m.log())).sum(dim=1)
        + (q * (q.log() - m.log())).sum(dim=1)
    )
    return (1.0 - js / np.log(2.0)).clamp(0.0, 1.0)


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
def extract_paired(model, original_loader, augmented_loader, device):
    """Extract original-view scores/features and paired-view prediction stability."""
    result = {"MSP": [], "Energy": [], "features": [], "consistency": []}
    correct = total = 0

    for (images, labels), (aug_images, aug_labels) in zip(
        original_loader, augmented_loader
    ):
        if not torch.equal(labels, aug_labels):
            raise RuntimeError("Original and augmented loaders are not aligned.")

        logits, features = model(images.to(device), return_features=True)
        aug_logits = model(aug_images.to(device))

        result["MSP"].append(
            torch.softmax(logits, dim=1).max(dim=1).values.cpu()
        )
        # Larger logsumexp is treated as more ID-like.
        result["Energy"].append(torch.logsumexp(logits, dim=1).cpu())
        result["features"].append(features.cpu())
        result["consistency"].append(js_consistency(logits, aug_logits).cpu())

        correct += int((logits.argmax(dim=1).cpu() == labels).sum())
        total += int(labels.shape[0])

    if total == 0:
        raise ValueError("Evaluation dataset is empty.")

    return {
        "MSP": torch.cat(result["MSP"]).numpy(),
        "Energy": torch.cat(result["Energy"]).numpy(),
        "features": torch.cat(result["features"]),
        "consistency": torch.cat(result["consistency"]).numpy(),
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


def add_fusion_scores(scores, energy_cal, knn_cal, alpha_fixed):
    energy_z = standardize(scores["Energy"], energy_cal)
    knn_z = standardize(scores["kNN"], knn_cal)
    consistency = np.asarray(scores["consistency"], dtype=np.float64)

    scores["FixedFusion"] = (
        alpha_fixed * energy_z + (1.0 - alpha_fixed) * knn_z
    )
    # Consistency is itself alpha: stable predictions trust Energy more;
    # unstable predictions trust feature-space kNN more.
    scores["CGF"] = consistency * energy_z + (1.0 - consistency) * knn_z


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate consistency-guided Energy/kNN fusion."
    )
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--checkpoint", default="./outputs/resnet18_cifar10_seed42.pt")
    parser.add_argument("--output", default="./outputs/cgf_results_seed42.csv")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bank-size", type=int, default=45000)
    parser.add_argument("--knn-k", type=int, default=50)
    parser.add_argument("--alpha-fixed", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-limit", type=int, default=0,
                        help="Debug only; 0 means use complete evaluation sets.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if not 0.0 <= args.alpha_fixed <= 1.0:
        parser.error("--alpha-fixed must be in [0, 1].")
    if args.bank_size < 1 or args.knn_k < 1:
        parser.error("--bank-size and --knn-k must be positive.")

    device = device_from_arg(args.device)
    try:
        checkpoint = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )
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

    # Memory bank: only the classifier's ID training split.
    bank_dataset = CIFAR10(
        args.data_root, train=True, download=True, transform=eval_tf
    )
    bank_loader = make_loader(
        Subset(bank_dataset, list(map(int, bank_indices))),
        args.batch_size, args.num_workers, device
    )
    print(f"Extracting ID feature bank ({len(bank_indices)} images) ...")
    bank_features = extract_bank(model, bank_loader, device)

    # Held-out ID validation data is used only for score calibration.
    val_original = CIFAR10(
        args.data_root, train=True, download=True, transform=eval_tf
    )
    val_augmented = CIFAR10(
        args.data_root, train=True, download=True, transform=aug_tf
    )
    val_original_loader = make_loader(
        Subset(val_original, list(map(int, val_indices))),
        args.batch_size, args.num_workers, device
    )
    val_augmented_loader = make_loader(
        Subset(val_augmented, list(map(int, val_indices))),
        args.batch_size, args.num_workers, device
    )
    print("Calibrating score scales on held-out ID validation data ...")
    val_scores = extract_paired(
        model, val_original_loader, val_augmented_loader, device
    )
    val_scores["kNN"] = knn_scores(
        val_scores["features"], bank_features, args.knn_k, device
    )
    energy_cal = fit_standardizer(val_scores["Energy"])
    knn_cal = fit_standardizer(val_scores["kNN"])
    print(
        "Calibration: "
        f"Energy mean/std={energy_cal[0]:.6f}/{energy_cal[1]:.6f}; "
        f"kNN mean/std={knn_cal[0]:.6f}/{knn_cal[1]:.6f}; "
        f"ID-val consistency mean={val_scores['consistency'].mean():.4f}"
    )

    limit = args.eval_limit
    id_original = CIFAR10(
        args.data_root, train=False, download=True, transform=eval_tf
    )
    id_augmented = CIFAR10(
        args.data_root, train=False, download=True, transform=aug_tf
    )
    if limit:
        id_original = Subset(id_original, range(min(len(id_original), limit)))
        id_augmented = Subset(id_augmented, range(min(len(id_augmented), limit)))
    id_scores = extract_paired(
        model,
        make_loader(id_original, args.batch_size, args.num_workers, device),
        make_loader(id_augmented, args.batch_size, args.num_workers, device),
        device,
    )
    id_scores["kNN"] = knn_scores(
        id_scores["features"], bank_features, args.knn_k, device
    )
    add_fusion_scores(id_scores, energy_cal, knn_cal, args.alpha_fixed)

    ood_datasets = {
        "OOD_CIFAR100": (
            CIFAR100(args.data_root, train=False, download=True, transform=eval_tf),
            CIFAR100(args.data_root, train=False, download=True, transform=aug_tf),
        ),
        "OOD_SVHN": (
            SVHN(args.data_root, split="test", download=True, transform=eval_tf),
            SVHN(args.data_root, split="test", download=True, transform=aug_tf),
        ),
    }

    methods = ["MSP", "Energy", "kNN", "FixedFusion", "CGF"]
    rows = []
    for dataset_name, (original_ds, augmented_ds) in ood_datasets.items():
        if limit:
            n = min(len(original_ds), limit)
            original_ds = Subset(original_ds, range(n))
            augmented_ds = Subset(augmented_ds, range(n))

        print(f"Extracting {dataset_name} ...")
        ood_scores = extract_paired(
            model,
            make_loader(original_ds, args.batch_size, args.num_workers, device),
            make_loader(augmented_ds, args.batch_size, args.num_workers, device),
            device,
        )
        ood_scores["kNN"] = knn_scores(
            ood_scores["features"], bank_features, args.knn_k, device
        )
        add_fusion_scores(ood_scores, energy_cal, knn_cal, args.alpha_fixed)

        for method in methods:
            metrics = ood_metrics(id_scores[method], ood_scores[method])
            row = {
                "OOD_dataset": dataset_name,
                "method": method,
                "AUROC": round(metrics["AUROC"], 6),
                "FPR95": round(metrics["FPR95"], 6),
                "ID_accuracy": round(id_scores["accuracy"], 6),
                "ID_n": len(id_scores[method]),
                "OOD_n": len(ood_scores[method]),
                "bank_n": len(bank_features),
                "knn_k": args.knn_k,
                "alpha_fixed": args.alpha_fixed,
                "ID_val_energy_mean": energy_cal[0],
                "ID_val_energy_std": energy_cal[1],
                "ID_val_knn_mean": knn_cal[0],
                "ID_val_knn_std": knn_cal[1],
                "ID_val_consistency_mean": round(
                    float(val_scores["consistency"].mean()), 6
                ),
                "ID_test_consistency_mean": round(
                    float(id_scores["consistency"].mean()), 6
                ),
                "OOD_consistency_mean": round(
                    float(ood_scores["consistency"].mean()), 6
                ),
                "checkpoint_epoch": int(checkpoint["epoch"]),
                "seed": seed,
            }
            rows.append(row)
            print(
                f"{dataset_name:13s} {method:11s} "
                f"AUROC={metrics['AUROC']:.4f} "
                f"FPR95={metrics['FPR95']:.4f}"
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"ID test accuracy: {id_scores['accuracy']:.2%}")
    print(f"Results saved to {output}")
    print("Note: calibration used held-out CIFAR-10 validation data only.")


if __name__ == "__main__":
    main()
