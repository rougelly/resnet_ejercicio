
import os
import json
import yaml
from pathlib import Path

def download_dataset():

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    #PROJECT_DIR = Path("/content/project")
    PROJECT_DIR = Path(__file__).resolve().parents[1]

    CONFIG_PATH = PROJECT_DIR / "configs/kaggle_template.yaml"

    DATA_DIR = PROJECT_DIR / "data/"

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load config
    # --------------------------------------------------------

    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    KAGGLE_USERNAME = config["kaggle"]["username"]

    KAGGLE_KEY = config["kaggle"]["key"]

    DATASET_NAME = config["kaggle"]["dataset"]

    # --------------------------------------------------------
    # Create kaggle.json
    # --------------------------------------------------------

    os.makedirs("/root/.kaggle", exist_ok=True)

    kaggle_creds = {
        "username": KAGGLE_USERNAME,
        "key": KAGGLE_KEY
    }

    with open("/root/.kaggle/kaggle.json", "w") as f:
        json.dump(kaggle_creds, f)

    os.chmod("/root/.kaggle/kaggle.json", 0o600)

    print("kaggle.json configurado")

    # --------------------------------------------------------
    # Install Kaggle API
    # --------------------------------------------------------

    os.system("pip install -q kaggle")

    # --------------------------------------------------------
    # Download dataset
    # --------------------------------------------------------

    dataset_files = list(DATA_DIR.glob("*"))

    if len(dataset_files) == 0:

        print("\nDescargando dataset...\n")

        command = (
            f"kaggle datasets download "
            f"-d {DATASET_NAME} "
            f"-p {DATA_DIR} "
            f"--unzip"
        )

        os.system(command)

        print("\nDataset descargado correctamente.")

    else:

        print("\nDataset ya existe.")

    # --------------------------------------------------------
    # Show structure
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("DATASET STRUCTURE")
    print("=" * 60)

    for root, dirs, files in os.walk(DATA_DIR):

        depth = root.replace(str(DATA_DIR), "").count(os.sep)

        if depth > 2:
            continue

        indent = "  " * depth

        print(f"{indent}{os.path.basename(root)}/")

        for file in files[:5]:
            print(f"{indent}  {file}")

        if len(files) > 5:
            print(f"{indent}  ... ({len(files)} files)")
