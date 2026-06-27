import os
import random
import numpy as np
import torch

from torch.utils.data import DataLoader

from data.client_dataset import create_client_loaders
from fl.models import CNN
from fl.trainer import train_local
from fl.aggregation import fedavg
from fl.loss_eval import evaluate

from evaluation.metrics import jains_fairness
from evaluation.logger import ExperimentLogger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_baseline(
    cfg,
    train_dataset,
    test_dataset,
    client_dict,
    experiment_name,
):

    set_seed(cfg.seed)

    save_dir = os.path.join(cfg.save_dir, experiment_name)
    os.makedirs(save_dir, exist_ok=True)

    logger = ExperimentLogger(save_dir)

    global_model = CNN(num_classes=cfg.num_classes).to(cfg.device)

    history = {
        "round": [],
        "test_acc": [],
        "test_loss": [],
        "local_loss": [],
        "fairness": [],
    }

    participation = np.zeros(cfg.num_clients)

    best_acc = 0.0
    best_round = 0
    best_loss = 0.0

    ####################################################
    # Test Loader
    ####################################################

    test_loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
    )

    ####################################################
    # Client Loaders
    ####################################################

    client_loaders = create_client_loaders(
        train_dataset,
        client_dict,
        batch_size=cfg.local_batch_size,
    )

    ####################################################
    # Initial Evaluation
    ####################################################

    test_loss, test_acc = evaluate(
        global_model,
        test_loader,
        cfg.device,
    )

    print(f"[Round 0] Test Acc={test_acc:.4f}")

    ####################################################
    # Federated Training
    ####################################################

    for rnd in range(1, cfg.num_rounds + 1):

        selected = random.sample(
            range(cfg.num_clients),
            cfg.clients_per_round,
        )

        local_weights = []
        local_sizes = []
        local_losses = []

        for cid in selected:

            participation[cid] += 1

            loader = client_loaders[cid]

            local_model = CNN(
                num_classes=cfg.num_classes
            ).to(cfg.device)

            local_model.load_state_dict(
                global_model.state_dict()
            )

            loss = train_local(
                local_model,
                loader,
                cfg,
            )

            local_weights.append(
                local_model.state_dict()
            )

            local_sizes.append(
                len(client_dict[cid])
            )

            local_losses.append(loss)

        ################################################

        new_weights = fedavg(
            local_weights,
            local_sizes,
        )

        global_model.load_state_dict(new_weights)

        ################################################

        test_loss, test_acc = evaluate(
            global_model,
            test_loader,
            cfg.device,
        )

        fairness = jains_fairness(participation)

        avg_loss = float(np.mean(local_losses))

        history["round"].append(rnd)
        history["test_acc"].append(test_acc)
        history["test_loss"].append(test_loss)
        history["local_loss"].append(avg_loss)
        history["fairness"].append(fairness)

        print(
            f"[Round {rnd:03d}] "
            f"Selected={selected} "
            f"LocalLoss={avg_loss:.4f} "
            f"TestAcc={test_acc:.4f} "
            f"Fairness={fairness:.4f}"
        )

        if test_acc > best_acc:

            best_acc = test_acc
            best_round = rnd
            best_loss = test_loss

            logger.save_model(global_model)

    ####################################################
    # Save Results
    ####################################################

    summary = {
        "best_test_acc": float(best_acc),
        "best_round": int(best_round),
        "best_test_loss_at_best_acc": float(best_loss),
        "final_test_acc": float(history["test_acc"][-1]),
        "final_test_loss": float(history["test_loss"][-1]),
        "final_fairness": float(history["fairness"][-1]),
        "config": cfg.__dict__,
    }

    logger.save_history(history)
    logger.save_summary(summary)
    logger.save_config(cfg)

    print("\nExperiment complete.")
    print(save_dir)

    return history, summary