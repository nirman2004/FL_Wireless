"""
config.py

Central configuration for the Federated Learning experiments.
"""

from dataclasses import dataclass
import torch


@dataclass
class Config:

    # ===============================
    # General
    # ===============================
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    experiment_name: str = "FedAvg"

    # ===============================
    # Dataset
    # ===============================
    dataset_name: str = "cifar10"

    num_classes: int = 10

    # ===============================
    # Federated Learning
    # ===============================
    num_clients: int = 20

    clients_per_round: int = 5

    num_rounds: int = 50

    local_epochs: int = 2

    local_batch_size: int = 64

    # ===============================
    # Partition
    # ===============================
    partition_type: str = "dirichlet"
    # options:
    # iid
    # dirichlet

    dirichlet_alpha: float = 0.1

    # ===============================
    # Optimizer
    # ===============================
    lr: float = 0.01

    momentum: float = 0.9

    weight_decay: float = 5e-4

    # ===============================
    # Scheduler
    # ===============================
    scheduler: str = "cosine"

    # ===============================
    # Saving
    # ===============================
    save_dir: str = "./outputs"

    save_model: bool = True

    save_history: bool = True

    # ===============================
    # Evaluation
    # ===============================
    eval_every: int = 1