"""
data/client_dataset.py

Creates PyTorch DataLoaders for each client.
"""
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Subset


# ==========================================================
# Client Loaders
# ==========================================================

def create_client_loaders(
    train_dataset,
    client_dict,
    batch_size=64,
    num_workers=2,
):
    """
    Creates one DataLoader for each client.

    Parameters
    ----------
    train_dataset : torchvision Dataset

    client_dict : dict
        client_id -> sample indices

    batch_size : int

    Returns
    -------
    dict
        client_id -> DataLoader
    """

    client_loaders = {}

    for client_id, indices in client_dict.items():

        subset = Subset(train_dataset, indices)

        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        client_loaders[client_id] = loader

    return client_loaders


# ==========================================================
# Test Loader
# ==========================================================

def create_test_loader(
    test_dataset,
    batch_size=256,
    num_workers=2,
):
    """
    Creates the global test loader.
    """

    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


# ==========================================================
# Client Sizes
# ==========================================================

def get_client_sizes(client_dict):
    """
    Returns

    client_id -> number of samples
    """

    return {
        cid: len(indices)
        for cid, indices in client_dict.items()
    }