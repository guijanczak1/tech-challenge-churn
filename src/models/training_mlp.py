import logging
import numpy as np
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score,
)
from src.config.settings import (
    SEED, MLFLOW_EXPERIMENT,
    MLP_HIDDEN_DIMS, MLP_DROPOUT, MLP_BATCH_SIZE,
    MLP_EPOCHS, MLP_LR, MLP_PATIENCE,
)
from src.models.mlp_torch import MLP, EarlyStopping, make_dataloaders, train_epoch, eval_epoch

logger = logging.getLogger(__name__)


def get_predictions(model: MLP, X: np.ndarray, device: str = "cpu"):
    model.eval()
    tensor = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        proba = torch.sigmoid(model(tensor)).cpu().numpy()
    return (proba >= 0.5).astype(int), proba


def compute_metrics(model: MLP, X: np.ndarray, y, device: str = "cpu") -> dict:
    y_pred, y_proba = get_predictions(model, X, device)
    return {
        "roc_auc":   round(roc_auc_score(y, y_proba), 4),
        "pr_auc":    round(average_precision_score(y, y_proba), 4),
        "f1":        round(f1_score(y, y_pred, zero_division=0), 4),
        "precision": round(precision_score(y, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y, y_pred, zero_division=0), 4),
    }


def run_mlp_training(
    X_train_proc, y_train,
    X_val_proc,   y_val,
    X_test_proc,  y_test,
    hidden_dims=MLP_HIDDEN_DIMS,
    dropout=MLP_DROPOUT,
    batch_size=MLP_BATCH_SIZE,
    epochs=MLP_EPOCHS,
    lr=MLP_LR,
    patience=MLP_PATIENCE,
    device: str = "cpu",
):
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    input_example = X_train_proc[:5].astype(np.float32)
    pos_weight = min(
    float((y_train == 0).sum() / (y_train == 1).sum()),
    2.0   # limita o peso máximo
)
    logger.info("pos_weight para balanceamento: %.2f", pos_weight)

    input_dim = X_train_proc.shape[1]
    model = MLP(input_dim, hidden_dims, dropout)
    logger.info("MLP criada | input_dim=%d | hidden=%s", input_dim, hidden_dims)

    train_loader, val_loader = make_dataloaders(
        X_train_proc, y_train, X_val_proc, y_val, batch_size
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )
    early_stop = EarlyStopping(patience=patience)

    history = {"train_loss": [], "val_loss": []}

    params = {
        "hidden_dims": str(hidden_dims),
        "dropout": dropout,
        "batch_size": batch_size,
        "lr": lr,
        "patience": patience,
        "pos_weight": pos_weight,
        "seed": SEED,
        "input_dim": input_dim,
    }

    with mlflow.start_run(run_name="MLP_PyTorch"):
        mlflow.set_tag("model_type", "MLP")
        mlflow.log_params(params)

        model.to(device)
        for epoch in range(1, epochs + 1):
            t_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            v_loss = eval_epoch(model, val_loader, criterion, device)

            history["train_loss"].append(t_loss)
            history["val_loss"].append(v_loss)
            scheduler.step(v_loss)

            mlflow.log_metrics(
                {"epoch_train_loss": t_loss, "epoch_val_loss": v_loss}, step=epoch
            )

            if epoch % 10 == 0:
                logger.info(
                    "Época %3d | train_loss: %.4f | val_loss: %.4f | lr: %.6f",
                    epoch, t_loss, v_loss, optimizer.param_groups[0]["lr"],
                )

            if early_stop.step(v_loss, model):
                logger.info("Early stopping acionado na época %d", epoch)
                break

        early_stop.restore(model)
        history["epochs_trained"] = len(history["train_loss"])

        mlflow.log_metric("epochs_trained", history["epochs_trained"])

        metrics = compute_metrics(model, X_test_proc, y_test, device)
        mlflow.log_metrics(metrics)
        mlflow.pytorch.log_model(model, name="model")

        logger.info("MLP finalizada | épocas: %d | métricas: %s",
                    history["epochs_trained"], metrics)

    return model, metrics, history