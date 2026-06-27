"""
evaluation/logger.py

Utilities for saving experiment results.
"""

import os
import json
import torch


class ExperimentLogger:

    def __init__(self, save_dir):

        self.save_dir = save_dir

        os.makedirs(save_dir, exist_ok=True)

    # ---------------------------------------------------
    # Save model
    # ---------------------------------------------------

    def save_model(self, model, filename="best_model.pth"):

        path = os.path.join(self.save_dir, filename)

        torch.save(model.state_dict(), path)

    # ---------------------------------------------------
    # Save history
    # ---------------------------------------------------

    def save_history(self, history, filename="history.json"):

        path = os.path.join(self.save_dir, filename)

        with open(path, "w") as f:
            json.dump(history, f, indent=4)

    # ---------------------------------------------------
    # Save summary
    # ---------------------------------------------------

    def save_summary(self, summary, filename="summary.json"):

        path = os.path.join(self.save_dir, filename)

        with open(path, "w") as f:
            json.dump(summary, f, indent=4)

    # ---------------------------------------------------
    # Save config
    # ---------------------------------------------------

    def save_config(self, cfg, filename="config.json"):

        path = os.path.join(self.save_dir, filename)

        with open(path, "w") as f:
            json.dump(cfg.__dict__, f, indent=4)