"""
evaluation/plots.py

Visualization utilities for Federated Learning experiments.

Generates:

    • Accuracy Curve
    • Loss Curve
    • Fairness Curve
    • IID vs non-IID comparison

Author: NIRMAN DEY
"""

import os
import matplotlib.pyplot as plt


# ============================================================
# Create Figure Directory
# ============================================================

def create_figure_dir(base_dir):

    figure_dir = os.path.join(base_dir, "figures")

    os.makedirs(figure_dir, exist_ok=True)

    return figure_dir


# ============================================================
# Accuracy Curve
# ============================================================

def plot_accuracy(history,
                  save_dir=None,
                  filename="accuracy.png"):

    plt.figure(figsize=(8,5))

    plt.plot(
        history["round"],
        history["test_acc"],
        linewidth=2
    )

    plt.xlabel("Communication Round")
    plt.ylabel("Test Accuracy")
    plt.title("Global Test Accuracy")
    plt.grid(True)

    if save_dir is not None:

        plt.savefig(
            os.path.join(save_dir, filename),
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


# ============================================================
# Loss Curve
# ============================================================

def plot_loss(history,
              save_dir=None,
              filename="loss.png"):

    plt.figure(figsize=(8,5))

    plt.plot(
        history["round"],
        history["test_loss"],
        linewidth=2
    )

    plt.xlabel("Communication Round")
    plt.ylabel("Test Loss")
    plt.title("Global Test Loss")
    plt.grid(True)

    if save_dir is not None:

        plt.savefig(
            os.path.join(save_dir, filename),
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


# ============================================================
# Fairness Curve
# ============================================================

def plot_fairness(history,
                  save_dir=None,
                  filename="fairness.png"):

    plt.figure(figsize=(8,5))

    plt.plot(
        history["round"],
        history["fairness"],
        linewidth=2
    )

    plt.xlabel("Communication Round")
    plt.ylabel("Jain Fairness Index")
    plt.title("Client Participation Fairness")
    plt.grid(True)

    if save_dir is not None:

        plt.savefig(
            os.path.join(save_dir, filename),
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


# ============================================================
# Combined Curves
# ============================================================

def plot_training_curves(history,
                         save_dir=None):

    plot_accuracy(
        history,
        save_dir,
        "accuracy.png"
    )

    plot_loss(
        history,
        save_dir,
        "loss.png"
    )

    plot_fairness(
        history,
        save_dir,
        "fairness.png"
    )


# ============================================================
# IID vs non-IID Accuracy
# ============================================================

def plot_compare(iid_history,
                 noniid_history,
                 save_dir=None,
                 filename="iid_vs_noniid.png"):

    plt.figure(figsize=(9,6))

    plt.plot(
        iid_history["round"],
        iid_history["test_acc"],
        linewidth=2,
        label="IID"
    )

    plt.plot(
        noniid_history["round"],
        noniid_history["test_acc"],
        linewidth=2,
        label="Dirichlet α=0.5"
    )

    plt.xlabel("Communication Round")

    plt.ylabel("Test Accuracy")

    plt.title("IID vs Non-IID")

    plt.grid(True)

    plt.legend()

    if save_dir is not None:

        plt.savefig(
            os.path.join(save_dir, filename),
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


# ============================================================
# Partition Histogram
# ============================================================

def plot_partition_histogram(client_histograms,
                             save_dir=None,
                             filename="partition.png"):

    plt.figure(figsize=(10,6))

    for client_id, hist in client_histograms.items():

        plt.plot(
            hist,
            alpha=0.7
        )

    plt.xlabel("Class")

    plt.ylabel("Samples")

    plt.title("Client Label Distribution")

    plt.grid(True)

    if save_dir is not None:

        plt.savefig(
            os.path.join(save_dir, filename),
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()