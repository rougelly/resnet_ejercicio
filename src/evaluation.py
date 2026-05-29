import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import pandas as pd

from torchvision.utils import save_image

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, test_loader, config):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    exp_name = config["experiment_name"]
    exp_dir = f"outputs/{exp_name}"
    os.makedirs(exp_dir, exist_ok=True)

    # ============================================================
    # STORAGE
    # ============================================================

    y_true = []
    y_pred = []
    y_prob = []

    num_classes = config["num_classes"]

    # ============================================================
    # MISCLASSIFIED STORAGE
    # ============================================================

    misclassified = []
    max_errors = 5
    error_count = 0

    # ============================================================
    # INFERENCE LOOP
    # ============================================================

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

            # ----------------------------------------------------
            # PROBABILITIES
            # ----------------------------------------------------
            if num_classes == 2:
                y_prob.extend(probs[:, 1].cpu().numpy())
            else:
                y_prob.extend(probs.cpu().numpy())

            # ----------------------------------------------------
            # MISCLASSIFIED DETECTION
            # ----------------------------------------------------

            for i in range(images.size(0)):

                if preds[i] != labels[i] and error_count < max_errors:

                    misclassified.append({
                        "image": images[i].cpu(),
                        "true": labels[i].item(),
                        "pred": preds[i].item()
                    })

                    error_count += 1

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    # ============================================================
    # METRICS
    # ============================================================

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted"),
        "recall": recall_score(y_true, y_pred, average="weighted"),
        "f1": f1_score(y_true, y_pred, average="weighted"),
    }

    try:
        if num_classes == 2:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        else:
            metrics["roc_auc"] = roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr"
            )
    except:
        metrics["roc_auc"] = None

    # ============================================================
    # SAVE METRICS
    # ============================================================

    with open(f"{exp_dir}/test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # ============================================================
    # CONFUSION MATRIX
    # ============================================================

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(f"{exp_dir}/confusion_matrix.png")
    plt.close()

    # ============================================================
    # ROC CURVE (BINARY ONLY)
    # ============================================================

    if num_classes == 2:

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)

        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.title("ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.savefig(f"{exp_dir}/roc_curve.png")
        plt.close()

    # ============================================================
    # CLASSIFICATION REPORT
    # ============================================================

    report = classification_report(y_true, y_pred, output_dict=True)

    with open(f"{exp_dir}/classification_report.json", "w") as f:
        json.dump(report, f, indent=4)

    # ============================================================
    # SAVE MISCLASSIFIED IMAGES
    # ============================================================

    error_dir = os.path.join(exp_dir, "misclassified")
    os.makedirs(error_dir, exist_ok=True)

    for idx, item in enumerate(misclassified):

        save_image(
            item["image"],
            os.path.join(
                error_dir,
                f"{idx}_true{item['true']}_pred{item['pred']}.png"
            )
        )

    # ============================================================
    # SAVE MISCLASSIFIED CSV
    # ============================================================

    df = pd.DataFrame([
        {
            "index": i,
            "true": item["true"],
            "pred": item["pred"]
        }
        for i, item in enumerate(misclassified)
    ])

    df.to_csv(os.path.join(error_dir, "misclassified.csv"), index=False)

    # ============================================================
    # FINAL
    # ============================================================

    print(f"\nEvaluation completada en: {exp_dir}")

    return metrics