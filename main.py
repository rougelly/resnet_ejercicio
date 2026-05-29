import argparse
import yaml

from src.dataset import download_dataset
from src.eda import run_eda

from src.preprocessing import get_transforms
from src.dataloaders import create_dataloaders

from src.train import train_model, get_model
from src.evaluation import evaluate_model
from src.gradcam import run_gradcam
import torch


def main():

    # --------------------------------------------------------
    # LOAD CONFIG
    # --------------------------------------------------------

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("INICIANDO PIPELINE")
    print("=" * 60)

    print(f"Experimento: {config['experiment_name']}")
    print(f"Modelo: {config['model']}")

    # --------------------------------------------------------
    # 1. DATASET
    # --------------------------------------------------------

    download_dataset()

    # --------------------------------------------------------
    # 2. EDA
    # --------------------------------------------------------

    run_eda()

    # --------------------------------------------------------
    # 3. PREPROCESSING
    # --------------------------------------------------------

    train_tf, test_tf = get_transforms(config)

    # --------------------------------------------------------
    # 4. DATALOADERS (IMPORTANTE: 3 splits idealmente)
    # --------------------------------------------------------

    train_loader, val_loader, test_loader = create_dataloaders(
        config,
        train_tf,
        test_tf
    )

    # --------------------------------------------------------
    # 5. TRAINING
    # --------------------------------------------------------

    model = train_model(
        config,
        train_loader,
        val_loader
    )

    # --------------------------------------------------------
    # 6. LOAD BEST MODEL
    # --------------------------------------------------------

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_model(config)
    model.load_state_dict(
        torch.load(f"outputs/{config['experiment_name']}/best_model.pth")
    )
    model.to(device)

    # --------------------------------------------------------
    # 7. EVALUATION (TEST SET)
    # --------------------------------------------------------

    metrics = evaluate_model(
        model,
        test_loader,
        config
    )
    run_gradcam(model, test_loader, config, device)
    print("\n============================================================")
    print("PIPELINE COMPLETADO EXITOSAMENTE")
    print("============================================================")

    print(metrics)


if __name__ == "__main__":
    main()