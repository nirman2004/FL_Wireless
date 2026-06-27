"""
data/partition.py

Implements

1. IID partition
2. Dirichlet non-IID partition
3. Partition summary printing
"""

import numpy as np
from collections import Counter


# ==========================================================
# IID Partition
# ==========================================================

def iid_partition(labels, num_clients, seed=42):
    """
    Evenly split the dataset across clients.

    Returns
    -------
    client_dict : dict
        client_id -> list(indices)
    """

    rng = np.random.default_rng(seed)

    labels = np.array(labels)

    num_samples = len(labels)

    indices = np.arange(num_samples)

    rng.shuffle(indices)

    split_indices = np.array_split(indices, num_clients)

    client_dict = {}

    for cid in range(num_clients):
        client_dict[cid] = split_indices[cid].tolist()

    return client_dict


# ==========================================================
# Dirichlet Partition
# ==========================================================

def dirichlet_partition(
    labels,
    num_clients,
    alpha=0.5,
    seed=42,
):
    """
    Dirichlet non-IID partition.

    Parameters
    ----------
    labels : ndarray
    num_clients : int
    alpha : float

    Returns
    -------
    dict(client_id -> sample indices)
    """

    rng = np.random.default_rng(seed)

    labels = np.array(labels)

    n_classes = len(np.unique(labels))

    client_indices = [[] for _ in range(num_clients)]

    for c in range(n_classes):

        class_idx = np.where(labels == c)[0]

        rng.shuffle(class_idx)

        proportions = rng.dirichlet(
            np.repeat(alpha, num_clients)
        )

        split_points = (
            np.cumsum(proportions)[:-1] * len(class_idx)
        ).astype(int)

        split = np.split(class_idx, split_points)

        for client_id in range(num_clients):
            client_indices[client_id].extend(split[client_id])

    client_dict = {}

    for cid in range(num_clients):
        rng.shuffle(client_indices[cid])
        client_dict[cid] = client_indices[cid]

    return client_dict


# ==========================================================
# Histogram
# ==========================================================

def client_histogram(indices, labels, num_classes=10):
    """
    Returns histogram of labels for one client.
    """

    labels = np.array(labels)

    hist = np.zeros(num_classes, dtype=int)

    subset = labels[indices]

    counts = Counter(subset)

    for cls, cnt in counts.items():
        hist[cls] = cnt

    return hist


# ==========================================================
# Print Summary
# ==========================================================

def print_partition_summary(
    client_dict,
    labels,
    num_classes=10,
):
    """
    Prints partition statistics.
    """

    sizes = [
        len(v)
        for v in client_dict.values()
    ]

    print("=" * 80)
    print("Partition Summary")
    print("=" * 80)

    print(f"Number of clients: {len(client_dict)}")
    print(f"Min client size   : {min(sizes)}")
    print(f"Max client size   : {max(sizes)}")
    print(f"Mean client size  : {np.mean(sizes):.2f}")

    print("-" * 80)
    print("Showing first 10 client histograms:")

    for cid in list(client_dict.keys())[:10]:

        hist = client_histogram(
            client_dict[cid],
            labels,
            num_classes,
        )

        print(
            f"Client {cid:02d} | "
            f"n={len(client_dict[cid]):4d} | "
            f"hist={hist}"
        )

    print("=" * 80)