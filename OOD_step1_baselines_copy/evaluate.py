"""Evaluate MSP, Energy, and normalized-feature kNN on held-out ID/OOD tests."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10, CIFAR100, SVHN

from ood_core import (
    CIFARResNet18, device_from_arg, get_transforms, ood_metrics,
    set_seed, split_cifar10_indices
)


def make_loader(dataset, batch_size, num_workers, device, limit=0):
    if limit:
        dataset = Subset(dataset, range(min(len(dataset), limit)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=device.type == "cuda")


@torch.inference_mode()
def extract(model, loader, device):
    results = {"MSP": [], "Energy": [], "features": []}
    correct = count = 0
    for images, labels in loader:
        logits, features = model(images.to(device), return_features=True)
        results["MSP"].append(
            logits.softmax(dim=1).max(dim=1).values.cpu()
        )
        # Higher logsumexp = more ID-like. Original energy is its negative.
        results["Energy"].append(torch.logsumexp(logits, dim=1).cpu())
        results["features"].append(features.cpu())
        correct += int((logits.argmax(dim=1).cpu() == labels).sum())
        count += labels.shape[0]
    if not count:
        raise ValueError("Empty evaluation dataset.")
    return {
        "MSP": torch.cat(results["MSP"]).numpy(),
        "Energy": torch.cat(results["Energy"]).numpy(),
        "features": torch.cat(results["features"]),
        "accuracy": correct / count
    }


@torch.inference_mode()
def knn_scores(query_features, bank_features, k, device, chunk_size=256):
    if not 1 <= k <= len(bank_features):
        raise ValueError("k must be between 1 and the size of the memory bank.")
    bank = bank_features.to(device).T.contiguous()
    values = []
    for start in range(0, len(query_features), chunk_size):
        query = query_features[start:start + chunk_size].to(device)
        # Both vectors are L2-normalized. Cosine similarity is monotonic
        # in the negative squared Euclidean distance on this space.
        similarities = query @ bank
        kth_similarity = similarities.topk(k, dim=1).values[:, -1]
        values.append(kth_similarity.cpu().numpy())
    return np.concatenate(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--checkpoint", default="./outputs/resnet18_cifar10.pt")
    parser.add_argument("--output", default="./outputs/baseline_results.csv")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bank-size", type=int, default=5000,
                        help="For full-bank evaluation set 45000.")
    parser.add_argument("--knn-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None,
                        help="Defaults to training seed stored in checkpoint.")
    parser.add_argument("--eval-limit", type=int, default=0,
                        help="For debugging only; 0 means entire test sets.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = device_from_arg(args.device)

    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu",
                                weights_only=True)
    except TypeError:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
    seed = int(checkpoint["seed"] if args.seed is None else args.seed)
    if seed != int(checkpoint["seed"]):
        raise ValueError("Evaluation seed must match the checkpoint's train split.")
    set_seed(seed)

    model = CIFARResNet18().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    eval_tf = get_transforms(training=False)
    train_index, _ = split_cifar10_indices(seed)
    # Respect the checkpoint's training subset, if it was a debug run.
    train_index = train_index[:int(checkpoint["train_size"])]
    rng = np.random.default_rng(seed + 123)
    bank_index = rng.choice(
        train_index, size=min(args.bank_size, len(train_index)), replace=False
    )
    bank_ds = CIFAR10(args.data_root, train=True, download=True, transform=eval_tf)
    bank_loader = make_loader(
        Subset(bank_ds, list(map(int, bank_index))),
        args.batch_size, args.num_workers, device
    )
    bank = extract(model, bank_loader, device)["features"]

    datasets = {
        "ID_CIFAR10": CIFAR10(args.data_root, train=False, download=True,
                            transform=eval_tf),
        "OOD_CIFAR100": CIFAR100(args.data_root, train=False, download=True,
                               transform=eval_tf),
        "OOD_SVHN": SVHN(args.data_root, split="test", download=True,
                        transform=eval_tf),
    }
    all_scores = {}
    for name, dataset in datasets.items():
        print(f"Extracting {name} ...")
        loader = make_loader(dataset, args.batch_size, args.num_workers,
                             device, limit=args.eval_limit)
        current = extract(model, loader, device)
        current["kNN"] = knn_scores(
            current["features"], bank, args.knn_k, device
        )
        all_scores[name] = current

    id_scores = all_scores["ID_CIFAR10"]
    rows = []
    for ood_name in ["OOD_CIFAR100", "OOD_SVHN"]:
        for method in ["MSP", "Energy", "kNN"]:
            metrics = ood_metrics(id_scores[method], all_scores[ood_name][method])
            rows.append({
                "OOD_dataset": ood_name, "method": method,
                "AUROC": round(metrics["AUROC"], 6),
                "FPR95": round(metrics["FPR95"], 6),
                "ID_accuracy": round(id_scores["accuracy"], 6),
                "ID_n": len(id_scores[method]),
                "OOD_n": len(all_scores[ood_name][method]),
                "bank_n": len(bank), "knn_k": args.knn_k,
                "checkpoint_epoch": int(checkpoint["epoch"]),
            })
            print(f"{ood_name:13s} {method:6s} "
                  f"AUROC={metrics['AUROC']:.4f} "
                  f"FPR95={metrics['FPR95']:.4f}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"ID test accuracy: {id_scores['accuracy']:.2%}")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
