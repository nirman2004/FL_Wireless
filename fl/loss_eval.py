"""


Evaluation utilities for Federated Learning.
"""

import torch
import torch.nn as nn


# ==========================================================
# Evaluate Global Model
# ==========================================================

def evaluate(
    model,
    test_loader,
    device,
):
    """
    Evaluate the global model.

    Parameters
    ----------
    model : nn.Module

    test_loader : DataLoader

    device : torch.device or str

    Returns
    -------
    test_loss : float

    test_accuracy : float
    """

    model.eval()
    model.to(device)

    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = torch.max(outputs, dim=1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    avg_loss = running_loss / len(test_loader)

    accuracy = correct / total

    return avg_loss, accuracy