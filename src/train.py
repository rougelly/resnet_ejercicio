import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

from src.models.cnn import SimpleCNN


# ------------------------------------------------------------
# MODEL FACTORY
# ------------------------------------------------------------

def get_model(config):

    if config["model"] == "cnn":
        return SimpleCNN(num_classes=config["num_classes"])

    elif config["model"] == "resnet50":
        from src.models.resnet import ResNetModel
        return ResNetModel(num_classes=config["num_classes"])

    else:
        raise ValueError("Modelo no soportado")


# ------------------------------------------------------------
# TRAIN FUNCTION
# ------------------------------------------------------------

def train_model(config, train_loader, val_loader=None):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ========================================================
    # EXPERIMENT DIR
    # ========================================================

    exp_name = config["experiment_name"]
    exp_dir = f"outputs/{exp_name}"
    os.makedirs(exp_dir, exist_ok=True)

    # ========================================================
    # MODEL / LOSS / OPTIMIZER
    # ========================================================

    model = get_model(config).to(device)
    class_balancing = config.get("class_balancing", "none")

    if class_balancing == "weighted":

      from sklearn.utils.class_weight import compute_class_weight

      labels = [y for _, y in train_loader.dataset]
      classes = np.unique(labels)

      class_weights = compute_class_weight(
          class_weight="balanced",
          classes=classes,
          y=labels
      )

      class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

      criterion = nn.CrossEntropyLoss(weight=class_weights)

    elif class_balancing == "focal":

        class FocalLoss(nn.Module):
            def __init__(self, gamma=2):
                super().__init__()
                self.gamma = gamma
                self.ce = nn.CrossEntropyLoss(reduction="none")

            def forward(self, inputs, targets):
                ce = self.ce(inputs, targets)
                pt = torch.exp(-ce)
                loss = (1 - pt) ** self.gamma * ce
                return loss.mean()

        criterion = FocalLoss()

    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"]
    )

    epochs = config["epochs"]

    # ========================================================
    # HISTORY
    # ========================================================

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    best_val_acc = 0.0

    # ========================================================
    # TRAIN LOOP
    # ========================================================

    for epoch in range(epochs):

        # -------------------
        # TRAIN
        # -------------------
        model.train()

        train_loss = 0.0
        y_true_train = []
        y_pred_train = []

        loop = tqdm(train_loader, desc=f"{exp_name} Epoch {epoch+1}/{epochs}")

        for images, labels in loop:

            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)

            y_true_train.extend(labels.detach().cpu().numpy())
            y_pred_train.extend(preds.detach().cpu().numpy())

        avg_train_loss = train_loss / len(train_loader)
        train_acc = accuracy_score(y_true_train, y_pred_train)

        # -------------------
        # VALIDATION
        # -------------------
        val_loss = 0.0
        y_true_val = []
        y_pred_val = []

        if val_loader is not None:

            model.eval()

            with torch.no_grad():

                for images, labels in val_loader:

                    images, labels = images.to(device), labels.to(device)

                    outputs = model(images)

                    loss = criterion(outputs, labels)

                    val_loss += loss.item()

                    preds = torch.argmax(outputs, dim=1)

                    y_true_val.extend(labels.cpu().numpy())
                    y_pred_val.extend(preds.cpu().numpy())

            avg_val_loss = val_loss / len(val_loader)
            val_acc = accuracy_score(y_true_val, y_pred_val)

        else:
            avg_val_loss = float("nan")
            val_acc = float("nan")

        # -------------------
        # SAVE HISTORY
        # -------------------

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch+1} | "
            f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        # -------------------
        # SAVE BEST MODEL
        # -------------------

        if val_loader is not None and val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"{exp_dir}/best_model.pth")

    # ========================================================
    # SAVE FINAL MODEL
    # ========================================================

    torch.save(model.state_dict(), f"{exp_dir}/last_model.pth")

    # ========================================================
    # SAVE LOGS
    # ========================================================

    pd.DataFrame(history).to_csv(f"{exp_dir}/logs.csv", index=False)

    # ========================================================
    # SAVE METRICS SUMMARY
    # ========================================================

    final_metrics = {
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1],
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "best_val_acc": best_val_acc
    }

    with open(f"{exp_dir}/metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=4)

    # ========================================================
    # LOSS CURVE
    # ========================================================

    plt.figure()
    plt.plot(history["epoch"], history["train_loss"], label="Train Loss")
    plt.plot(history["epoch"], history["val_loss"], label="Val Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.savefig(f"{exp_dir}/loss_curve.png")
    plt.close()

    # ========================================================
    # ACCURACY CURVE
    # ========================================================

    plt.figure()
    plt.plot(history["epoch"], history["train_acc"], label="Train Acc")
    plt.plot(history["epoch"], history["val_acc"], label="Val Acc")
    plt.title("Accuracy Curve")
    plt.legend()
    plt.savefig(f"{exp_dir}/accuracy_curve.png")
    plt.close()

    print(f"\nExperimento guardado en: {exp_dir}")

    return model