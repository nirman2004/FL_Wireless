"""
data/dataset.py

Loads the CIFAR-10 dataset with appropriate train/test transforms.
"""

from torchvision import datasets
from torchvision import transforms


# ==========================================================
# Train Transform
# ==========================================================

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2023, 0.1994, 0.2010),
    ),
])


# ==========================================================
# Test Transform
# ==========================================================

test_transform = transforms.Compose([
    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2023, 0.1994, 0.2010),
    ),
])


# ==========================================================
# Dataset Loader
# ==========================================================

def get_datasets(root="./data"):
    """
    Downloads (if needed) and returns:

        train_dataset
        test_dataset
    """

    train_dataset = datasets.CIFAR10(
        root=root,
        train=True,
        download=True,
        transform=train_transform,
    )

    test_dataset = datasets.CIFAR10(
        root=root,
        train=False,
        download=True,
        transform=test_transform,
    )

    return train_dataset, test_dataset


# ==========================================================
# Raw Labels
# ==========================================================

def get_train_labels(train_dataset):
    """
    Returns numpy array of training labels.
    Used for IID and Dirichlet partitioning.
    """

    return train_dataset.targets