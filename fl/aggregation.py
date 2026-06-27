"""
trainer/aggregation.py

FedAvg aggregation.
"""

from collections import OrderedDict
import torch


# ==========================================================
# FedAvg Aggregation
# ==========================================================

def fedavg(
    global_model,
    local_weights,
    local_sizes,
):
    """
    Performs weighted Federated Averaging.

    Parameters
    ----------
    global_model : nn.Module

    local_weights : list
        List of state_dicts returned by clients.

    local_sizes : list
        Number of samples used by each client.

    Returns
    -------
    global_model
        Updated global model.
    """

    total_samples = sum(local_sizes)

    global_dict = OrderedDict()

    # ------------------------------------------------------
    # Initialize all tensors with zeros
    # ------------------------------------------------------
    for key in local_weights[0].keys():
        global_dict[key] = torch.zeros_like(local_weights[0][key])

    # ------------------------------------------------------
    # Weighted averaging
    # ------------------------------------------------------
    for state_dict, num_samples in zip(local_weights, local_sizes):

        weight = num_samples / total_samples

        for key in global_dict.keys():

            global_dict[key] += state_dict[key] * weight

    # ------------------------------------------------------
    # Update Global Model
    # ------------------------------------------------------
    global_model.load_state_dict(global_dict)

    return global_model