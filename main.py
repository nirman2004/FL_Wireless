import os

from config import Config

from data.dataset import get_datasets
from data.partition import (
    iid_partition,
    dirichlet_partition,
    print_partition_summary
)

from experiments.exp_baseline import run_baseline


def main():

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    cfg = Config()

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset, test_dataset = get_datasets()

    train_labels = train_dataset.targets

    # --------------------------------------------------------
    # Partition
    # --------------------------------------------------------

    if cfg.partition_type.lower() == "iid":

        client_dict = iid_partition(
            train_labels,
            cfg.num_clients,
            seed=cfg.seed
        )

        experiment_name = (
            f"cifar10_iid_"
            f"N{cfg.num_clients}_"
            f"K{cfg.clients_per_round}_"
            f"R{cfg.num_rounds}_"
            f"E{cfg.local_epochs}_"
            f"seed{cfg.seed}"
        )

    elif cfg.partition_type.lower() == "dirichlet":

        client_dict = dirichlet_partition(
            train_labels,
            cfg.num_clients,
            cfg.dirichlet_alpha,
            seed=cfg.seed
        )

        experiment_name = (
            f"cifar10_alpha{cfg.dirichlet_alpha}_"
            f"N{cfg.num_clients}_"
            f"K{cfg.clients_per_round}_"
            f"R{cfg.num_rounds}_"
            f"E{cfg.local_epochs}_"
            f"seed{cfg.seed}"
        )

    else:
        raise ValueError("Unknown partition type.")

    # --------------------------------------------------------
    # Show partition statistics
    # --------------------------------------------------------

    print_partition_summary(
        client_dict,
        train_labels
    )

    # --------------------------------------------------------
    # Run FL
    # --------------------------------------------------------

    history, summary = run_baseline(
        cfg,
        train_dataset,
        test_dataset,
        client_dict,
        experiment_name
    )

    # --------------------------------------------------------
    # Print Summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    for key, value in summary.items():

        if key == "config":
            continue

        print(f"{key:30s}: {value}")

    print("=" * 70)


if __name__ == "__main__":
    main()