"""Diagnostic experiment for CGF V1 and ID-calibrated rank fusion.

Preserves the original ResNet-18, data splits, one-crop augmentation and
MSP/Energy/kNN calculations. Fits all score and rank calibration on ID
validation data only. CIFAR-100 and SVHN are exploratory test sets because
their V1 results have already been inspected. Do not select final
hyperparameters on these sets.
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
    """A single crop-only stochastic view; no horizontal flip."""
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


# Predeclared diagnostic cap, not fitted to OOD test performance.
ALPHA_CAP = 0.5
METHODS = [
    "MSP", "Energy", "kNN", "FixedFusion", "CGF", "Consistency",
    "FixedV1Matched", "FixedRankMatched", "CGF_Rank", "CGF_Reverse",
]


def empirical_midrank(values, reference):
    """Empirical ID-validation CDF; ties receive their midpoint rank."""
    values = np.asarray(values, dtype=np.float64)
    reference = np.sort(np.asarray(reference, dtype=np.float64))
    if reference.ndim != 1 or reference.size == 0:
        raise ValueError("Rank reference must be a nonempty 1D array.")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite consistency values.")
    left = np.searchsorted(reference, values, side="left")
    right = np.searchsorted(reference, values, side="right")
    return (left + right) / (2.0 * reference.size)


def fit_gate_calibration(val_scores):
    """Only held-out ID validation data enters this function."""
    reference = np.sort(np.asarray(val_scores["consistency"], dtype=np.float64))
    rank = empirical_midrank(reference, reference)
    return {
        "reference": reference,
        "v1_mean": float(reference.mean()),
        "rank_mean": float((ALPHA_CAP * rank).mean()),
    }


def add_diagnostic_scores(scores, energy_cal, knn_cal, alpha_fixed, gate_cal):
    add_fusion_scores(scores, energy_cal, knn_cal, alpha_fixed)
    e = standardize(scores["Energy"], energy_cal)
    k = standardize(scores["kNN"], knn_cal)
    c = np.asarray(scores["consistency"], dtype=np.float64)
    rank = empirical_midrank(c, gate_cal["reference"])
    a_rank = ALPHA_CAP * rank
    a_reverse = ALPHA_CAP * (1.0 - rank)
    a_v1_fixed = gate_cal["v1_mean"]
    a_rank_fixed = gate_cal["rank_mean"]

    scores["Consistency"] = c
    scores["FixedV1Matched"] = a_v1_fixed * e + (1 - a_v1_fixed) * k
    scores["FixedRankMatched"] = a_rank_fixed * e + (1 - a_rank_fixed) * k
    scores["CGF_Rank"] = a_rank * e + (1 - a_rank) * k
    scores["CGF_Reverse"] = a_reverse * e + (1 - a_reverse) * k
    scores["energy_z"] = e
    scores["knn_z"] = k
    scores["consistency_rank"] = rank
    scores["alpha_v1"] = c
    scores["alpha_rank"] = a_rank
    scores["alpha_reverse"] = a_reverse


def diagnostic_summary(name, scores):
    row = {"dataset": name, "n": len(scores["consistency"])}
    for key in ("consistency", "consistency_rank", "alpha_v1", "alpha_rank",
                "alpha_reverse", "energy_z", "knn_z"):
        values = np.asarray(scores[key], dtype=np.float64)
        row.update({
            key + "_mean": float(values.mean()),
            key + "_std": float(values.std()),
            key + "_p05": float(np.quantile(values, 0.05)),
            key + "_p25": float(np.quantile(values, 0.25)),
            key + "_p50": float(np.quantile(values, 0.50)),
            key + "_p75": float(np.quantile(values, 0.75)),
            key + "_p95": float(np.quantile(values, 0.95)),
        })
    return row


SAMPLE_FIELDS = METHODS + [
    "energy_z", "knn_z", "consistency_rank",
    "alpha_v1", "alpha_rank", "alpha_reverse",
]


def write_sample_rows(writer, name, scores):
    # sample_index denotes position in the evaluation loader, not the
    # original CIFAR-10 training index for the validation subset.
    columns = [np.asarray(scores[key]) for key in SAMPLE_FIELDS]
    for i, values in enumerate(zip(*columns)):
        writer.writerow([name, i, *map(float, values)])


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate consistency-guided Energy/kNN fusion."
    )
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--checkpoint", default="./outputs/resnet18_cifar10_seed42.pt")
    parser.add_argument("--output", default="./outputs/cgf_diagnostics_seed42.csv")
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

    gate_cal = fit_gate_calibration(val_scores)
    add_diagnostic_scores(val_scores, energy_cal, knn_cal, args.alpha_fixed, gate_cal)
    print(
        f"Gate calibration: V1 matched alpha={gate_cal['v1_mean']:.6f}; "
        f"Rank matched alpha={gate_cal['rank_mean']:.6f}; "
        f"Rank alpha cap={ALPHA_CAP:.2f}"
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
    add_diagnostic_scores(id_scores, energy_cal, knn_cal, args.alpha_fixed, gate_cal)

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

    methods = METHODS
    rows = []
    summaries = [
        diagnostic_summary("ID_Validation", val_scores),
        diagnostic_summary("ID_Test", id_scores),
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output.with_name(output.stem + "_summary.csv")
    samples_path = output.with_name(output.stem + "_samples.csv")

    with samples_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "sample_index", *SAMPLE_FIELDS])
        write_sample_rows(writer, "ID_Validation", val_scores)
        write_sample_rows(writer, "ID_Test", id_scores)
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
        add_diagnostic_scores(ood_scores, energy_cal, knn_cal, args.alpha_fixed, gate_cal)
        summaries.append(diagnostic_summary(dataset_name, ood_scores))
        with samples_path.open("a", newline="", encoding="utf-8") as f:
            write_sample_rows(csv.writer(f), dataset_name, ood_scores)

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
                "alpha_v1_matched": gate_cal["v1_mean"],
                "alpha_rank_matched": gate_cal["rank_mean"],
                "alpha_rank_cap": ALPHA_CAP,
                "ID_mean_alpha_rank": float(id_scores["alpha_rank"].mean()),
                "OOD_mean_alpha_rank": float(ood_scores["alpha_rank"].mean()),
                "ID_mean_alpha_reverse": float(id_scores["alpha_reverse"].mean()),
                "OOD_mean_alpha_reverse": float(ood_scores["alpha_reverse"].mean()),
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

    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    print(f"ID test accuracy: {id_scores['accuracy']:.2%}")
    print(f"Results saved to {output}")
    print(f"Distribution summaries saved to {summary_path}")
    print(f"Per-sample scores saved to {samples_path}")
    print("Calibration: held-out CIFAR-10 validation data only.")
    print("CIFAR-100/SVHN: exploratory diagnostics, not untouched confirmatory tests.")


if __name__ == "__main__":
    main()
