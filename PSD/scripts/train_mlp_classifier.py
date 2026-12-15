"""
Train the factual / personalised MLP router used by PSD.

This script consumes a JSONL file of ``(ht_file, score)`` pairs --- one
example per line -- and a directory of ``.npy`` hidden-state files,
splits them 80/20 into train/val, and writes the best-F1 checkpoint
to ``--output_path``.

Example
-------
::

    python scripts/train_mlp_classifier.py \\
        --jsonl_file data/dialogs_with_scores_total_01_filtered.jsonl \\
        --ht_dir data/hts \\
        --epochs 10 \\
        --output_path mlp_classifier_fact_persona.pth
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

# Allow ``python scripts/train_mlp_classifier.py`` from the repo root.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from psd.classifier import MLPClassifier
from psd.training.mlp_data import HtScoreDataset, mlp_collate_fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train factual vs personalised MLP classifier for PSD."
    )
    parser.add_argument("--jsonl_file", type=str, required=True,
                        help="JSONL file: one example per line with "
                             "'ht_file' and 'score' fields.")
    parser.add_argument("--ht_dir", type=str, required=True,
                        help="Directory containing the hidden-state .npy files.")
    parser.add_argument("--train_split_path", type=str,
                        default="data/train.jsonl")
    parser.add_argument("--val_split_path", type=str,
                        default="data/val.jsonl")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--output_path", type=str,
                        default="mlp_classifier_fact_persona.pth")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def split_jsonl(
    src_path: str, train_path: str, val_path: str, test_size: float, seed: int,
) -> None:
    """Stratify-free random split of a JSONL file into train/val files."""
    with open(src_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    train_lines, val_lines = train_test_split(
        lines, test_size=test_size, random_state=seed
    )
    os.makedirs(os.path.dirname(train_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(val_path) or ".", exist_ok=True)
    with open(train_path, "w", encoding="utf-8") as f:
        f.writelines(train_lines)
    with open(val_path, "w", encoding="utf-8") as f:
        f.writelines(val_lines)


def compute_class_weights(samples: List[dict], device: torch.device) -> torch.Tensor:
    """Return per-class CE weights inversely proportional to class frequency."""
    scores_all = np.concatenate([np.asarray(s["score"]) for s in samples])
    num_pos = int((scores_all == 1).sum())
    num_neg = int((scores_all == 0).sum())
    if num_pos == 0:
        pos_weight = 1.0
    else:
        pos_weight = num_neg / num_pos
    return torch.tensor([1.0, pos_weight], dtype=torch.float32, device=device)


def run_epoch(
    model, loader, criterion, device, optimizer=None,
):
    """One epoch of train (when ``optimizer`` is given) or eval."""
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    all_preds: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch_ht, batch_score, batch_mask in loader:
            batch_ht = batch_ht.to(device)
            batch_score = batch_score.to(device)
            batch_mask = batch_mask.to(device)

            output = model(batch_ht)                              # (B, T, 2)
            loss = criterion(output.permute(0, 2, 1), batch_score)
            loss = (loss * batch_mask).sum() / batch_mask.sum().clamp_min(1)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()

            if not is_train:
                preds = output.argmax(dim=-1).cpu().numpy()
                labels = batch_score.cpu().numpy()
                mask = batch_mask.cpu().numpy()
                all_preds.extend(preds[mask])
                all_labels.extend(labels[mask])

    avg_loss = total_loss / max(len(loader), 1)
    if is_train:
        return avg_loss, None
    val_f1 = f1_score(all_labels, all_preds, average="binary")
    return avg_loss, val_f1


def main() -> None:
    args = parse_args()

    # -------- Split --------
    split_jsonl(
        src_path=args.jsonl_file,
        train_path=args.train_split_path,
        val_path=args.val_split_path,
        test_size=args.test_size,
        seed=args.seed,
    )

    # -------- Datasets --------
    train_dataset = HtScoreDataset(args.train_split_path, args.ht_dir)
    val_dataset = HtScoreDataset(args.val_split_path, args.ht_dir)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=mlp_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=mlp_collate_fn,
    )

    # -------- Model --------
    sample_ht, _, _ = train_dataset[0]
    input_dim = sample_ht.shape[1]
    print(f"[info] Hidden dim of input features: {input_dim}")

    device = torch.device(args.device)
    model = MLPClassifier(input_dim=input_dim, hidden_dim=args.hidden_dim).to(device)

    # -------- Loss / optimiser --------
    class_weights = compute_class_weights(train_dataset.samples, device)
    print(f"[info] Class weights (factual, personalised): "
          f"{class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="none")
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # -------- Loop --------
    best_val_f1 = 0.0
    for epoch in range(args.epochs):
        train_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_f1 = run_epoch(model, val_loader, criterion, device)

        print(f"Epoch {epoch+1}/{args.epochs}: "
              f"Train Loss={train_loss:.6f}, "
              f"Val Loss={val_loss:.6f}, "
              f"Val F1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
            torch.save(model.state_dict(), args.output_path)
            print(f"  [save] Best model -> {args.output_path}")

    print(f"\n[done] Training finished. Best Val F1: {best_val_f1:.4f}")


if __name__ == "__main__":
    main()
