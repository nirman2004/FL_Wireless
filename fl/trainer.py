"""
fl/trainer.py

Local training utilities for FedAvg.
"""

import copy

import torch
import torch.nn as nn
import torch.optim as optim


# ==========================================================
# Local Training (Core)
# ==========================================================

def local_train(global_model, train_loader, cfg):
    """
    Performs local training for one client.

    Parameters
    ----------
    global_model : nn.Module
        Global model received from server.

    train_loader : DataLoader
        Client dataloader.

    cfg : Config

    Returns
    -------
    state_dict
        Updated model weights.

    avg_loss
        Average training loss.

    num_samples
        Number of local samples.
    """

    local_model = copy.deepcopy(global_model)
    local_model.to(cfg.device)
    local_model.train()

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        local_model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )

    running_loss = 0.0
    total_batches = 0

    for epoch in range(cfg.local_epochs):

        for images, labels in train_loader:

            images = images.to(cfg.device)
            labels = labels.to(cfg.device)

            optimizer.zero_grad()

            outputs = local_model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()
            total_batches += 1

    avg_loss = running_loss / total_batches

    num_samples = len(train_loader.dataset)

    return (
        local_model.state_dict(),
        avg_loss,
        num_samples,
    )


# ==========================================================
# Compatibility Wrapper
# ==========================================================

def train_local(model, train_loader, cfg):
    """
    Wrapper used by exp_baseline.py.

    Updates the supplied model in-place and returns only
    the average local loss.
    """

    state_dict, avg_loss, _ = local_train(
        model,
        train_loader,
        cfg,
    )

    model.load_state_dict(state_dict)

    return avg_loss