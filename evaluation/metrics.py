"""
evaluation/metrics.py

Evaluation metrics used throughout the project.

Currently contains:
    • Classification Accuracy
    • Average Loss
    • Jain's Fairness Index
    • Client Participation Statistics

Author: NIRMAN DEY
"""

from typing import List

import numpy as np
import torch


# ============================================================
# Classification Accuracy
# ============================================================

def compute_accuracy(correct: int, total: int) -> float:
    """
    Compute classification accuracy.

    Parameters
    ----------
    correct : int
        Number of correctly classified samples.

    total : int
        Total number of samples.

    Returns
    -------
    float
        Accuracy in [0,1]
    """

    if total == 0:
        return 0.0

    return correct / total


# ============================================================
# Average Loss
# ============================================================

def compute_average_loss(loss_sum: float, total_samples: int) -> float:
    """
    Average loss over a dataset.
    """

    if total_samples == 0:
        return 0.0

    return loss_sum / total_samples


# ============================================================
# Jain's Fairness Index
# ============================================================

def jains_fairness(participation_counts: List[int]) -> float:
    """
    Compute Jain's Fairness Index.

    J(x) = (Σx)^2 / (N Σx²)

    Returns
    -------
    float
        Value between 0 and 1.

    1 → perfectly fair
    """

    counts = np.asarray(participation_counts, dtype=np.float64)

    if np.sum(counts) == 0:
        return 0.0

    numerator = np.sum(counts) ** 2
    denominator = len(counts) * np.sum(counts ** 2)

    return float(numerator / denominator)


# ============================================================
# Participation Statistics
# ============================================================

def participation_statistics(participation_counts: List[int]) -> dict:
    """
    Returns useful statistics about client participation.
    """

    counts = np.asarray(participation_counts)

    return {
        "min": int(np.min(counts)),
        "max": int(np.max(counts)),
        "mean": float(np.mean(counts)),
        "std": float(np.std(counts)),
        "fairness": jains_fairness(participation_counts),
    }


# ============================================================
# Count Correct Predictions
# ============================================================

@torch.no_grad()
def count_correct(outputs: torch.Tensor,
                  labels: torch.Tensor):
    """
    Returns
    -------
    correct : int
    total : int
    """

    predictions = outputs.argmax(dim=1)

    correct = (predictions == labels).sum().item()

    total = labels.size(0)

    return correct, total


# ============================================================
# AverageMeter
# ============================================================

class AverageMeter:
    """
    Keeps track of averages.

    Useful for monitoring training.
    """

    def __init__(self):

        self.reset()

    def reset(self):

        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value, n=1):

        self.sum += value * n
        self.count += n

        if self.count > 0:
            self.avg = self.sum / self.count

    @property
    def value(self):

        return self.avg


# ============================================================
# Pretty Print Metrics
# ============================================================

def print_metrics(summary: dict):
    """
    Nicely print experiment summary.
    """

    print("=" * 70)

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key:30s}: {value:.4f}")
        else:
            print(f"{key:30s}: {value}")

    print("=" * 70)