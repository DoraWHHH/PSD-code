"""
Dataset and collator for training the factual / personalised MLP router.

Each training example consists of a sequence of target-model hidden
states stored as a ``.npy`` file (shape ``(seq_len, hidden_dim)``) and
an aligned 0/1 ``score`` vector indicating whether each token is
factual (0) or personalised (1).
"""

from __future__ import annotations

import json
import os
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class HtScoreDataset(Dataset):
    """Per-example loader for hidden-state / score pairs.

    Parameters
    ----------
    jsonl_file : str
        Path to a JSONL file where each line has at least ``ht_file``
        and ``score`` fields.
    ht_dir : str
        Directory containing the ``.npy`` files referenced by ``ht_file``.
    """

    def __init__(self, jsonl_file: str, ht_dir: str) -> None:
        self.samples: List[dict] = []
        self.ht_dir = ht_dir
        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        item = self.samples[idx]
        ht_path = os.path.join(self.ht_dir, item["ht_file"])
        ht = np.load(ht_path).astype(np.float32)            # (seq_len, hidden_dim)
        score = np.array(item["score"], dtype=np.int64)      # (seq_len,)
        mask = np.ones(len(score), dtype=np.bool_)           # all real positions
        return (
            torch.from_numpy(ht),
            torch.from_numpy(score),
            torch.from_numpy(mask),
        )


def mlp_collate_fn(batch):
    """Right-pad a list of ``(ht, score, mask)`` triples into batched tensors.

    Padded positions get ``mask=False`` so the cross-entropy loss can
    ignore them via masked averaging.
    """
    hts, scores, masks = zip(*batch)
    seq_lens = [ht.shape[0] for ht in hts]
    max_len = max(seq_lens)
    hidden_dim = hts[0].shape[1]
    bsz = len(batch)

    batch_ht = torch.zeros(bsz, max_len, hidden_dim, dtype=torch.float32)
    batch_score = torch.zeros(bsz, max_len, dtype=torch.long)
    batch_mask = torch.zeros(bsz, max_len, dtype=torch.bool)

    for i in range(bsz):
        seq_len = seq_lens[i]
        batch_ht[i, :seq_len, :] = hts[i]
        batch_score[i, :seq_len] = scores[i]
        batch_mask[i, :seq_len] = masks[i]

    return batch_ht, batch_score, batch_mask
