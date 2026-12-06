"""Train a CIFAR-10 ID classifier without using any OOD data."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from ood_core import (
    CIFARResNet18, device_from_arg, get_transforms,
    set_seed, split_cifar10_indices
)


@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        predictions = model(images).argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += labels.size(0)
    return correct / max(1, total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--checkpoint", default="./outputs/resnet18_cifar10.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0,
                        help="Only for debugging; 0 means full training split.")
    parser.add_argument("--val-limit", type=int, default=0,
                        help="Only for debugging; 0 means full validation split.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")

    set_seed(args.seed)
    device = device_from_arg(args.device)
    train_index, val_index = split_cifar10_indices(args.seed)
    if args.train_limit:
        train_index = train_index[:args.train_limit]
    if args.val_limit:
        val_index = val_index[:args.val_limit]

    train_ds = CIFAR10(args.data_root, train=True, download=True,
                       transform=get_transforms(training=True))
    val_ds = CIFAR10(args.data_root, train=True, download=True,
                     transform=get_transforms(training=False))
    train_loader = DataLoader(
        Subset(train_ds, list(map(int, train_index))),
        batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        Subset(val_ds, list(map(int, val_index))),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda")
    )

    model = CIFARResNet18().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9,
        weight_decay=5e-4, nesterov=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    criterion = nn.CrossEntropyLoss()
    path = Path(args.checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0

    print(f"Device: {device} | Train: {len(train_index)} | Val: {len(val_index)}")
    for epoch in range(args.epochs):
        model.train()
        loss_sum = n = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            batch_n = labels.size(0)
            loss_sum += loss.item() * batch_n
            n += batch_n
        scheduler.step()
        val_acc = accuracy(model, val_loader, device)
        if val_acc > best:
            best = val_acc
            torch.save({
                "state_dict": model.state_dict(),
                "seed": args.seed,
                "epoch": epoch + 1,
                "val_accuracy": val_acc,
                "train_size": int(len(train_index)),
                "val_size": int(len(val_index))
            }, path)
        print(f"Epoch {epoch + 1:03d}/{args.epochs:03d} | "
              f"loss={loss_sum / max(n, 1):.4f} | "
              f"val_acc={val_acc:.2%} | best={best:.2%}")
    print(f"Saved best checkpoint to {path}")


if __name__ == "__main__":
    main()
