
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

def run_eda():

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    #PROJECT_DIR = Path("/content/project")
    PROJECT_DIR = Path(__file__).resolve().parents[1]

    DATASET_PATH = PROJECT_DIR / "data/Tire Textures"

    OUTPUT_DIR = PROJECT_DIR / "outputs/eda"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    TRAIN_DIR = DATASET_PATH / "training_data"

    TEST_DIR = DATASET_PATH / "testing_data"

    # --------------------------------------------------------
    # Dataset structure
    # --------------------------------------------------------

    print("=" * 60)
    print("DATASET STRUCTURE")
    print("=" * 60)

    structure_lines = []

    for root, dirs, files in os.walk(DATASET_PATH):

        level = root.replace(str(DATASET_PATH), "").count(os.sep)

        indent = " " * 4 * level

        line = f"{indent}{os.path.basename(root)}/"

        print(line)

        structure_lines.append(line)

    # --------------------------------------------------------
    # Save structure
    # --------------------------------------------------------

    structure_path = OUTPUT_DIR / "dataset_report.txt"

    with open(structure_path, "w") as f:

        for line in structure_lines:

            f.write(line + "\n")

    # --------------------------------------------------------
    # Detect classes
    # --------------------------------------------------------

    train_classes = sorted([
        folder.name
        for folder in TRAIN_DIR.iterdir()
        if folder.is_dir()
    ])

    print("\nCLASSES DETECTED")

    for cls in train_classes:

        print(cls)

    # --------------------------------------------------------
    # Count images
    # --------------------------------------------------------

    train_counts = {}

    test_counts = {}

    for cls in train_classes:

        train_counts[cls] = len([
            f for f in (TRAIN_DIR / cls).iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

        test_counts[cls] = len([
            f for f in (TEST_DIR / cls).iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

    # --------------------------------------------------------
    # Save summary CSV
    # --------------------------------------------------------

    summary_df = pd.DataFrame({
        "class": list(train_counts.keys()),
        "train_count": list(train_counts.values()),
        "test_count": list(test_counts.values())
    })

    summary_df.to_csv(
        OUTPUT_DIR / "dataset_summary.csv",
        index=False
    )

    print("\nDataset summary saved")

    # --------------------------------------------------------
    # Analyze image sizes
    # --------------------------------------------------------

    image_paths = []

    for split_dir in [TRAIN_DIR, TEST_DIR]:

        for cls in train_classes:

            class_path = split_dir / cls

            for file in class_path.iterdir():

                if file.suffix.lower() in [".jpg", ".jpeg", ".png"]:

                    image_paths.append(file)

    widths = []

    heights = []

    formats = []

    for img_path in image_paths:

        try:

            img = Image.open(img_path)

            widths.append(img.size[0])

            heights.append(img.size[1])

            formats.append(img.format)

        except:

            pass

    # --------------------------------------------------------
    # Image statistics
    # --------------------------------------------------------

    stats_df = pd.DataFrame({
        "width": widths,
        "height": heights
    })

    stats_df.to_csv(
        OUTPUT_DIR / "image_statistics.csv",
        index=False
    )

    print("\nIMAGE STATISTICS")

    print(stats_df.describe())

    # --------------------------------------------------------
    # Plot train distribution
    # --------------------------------------------------------

    plt.figure(figsize=(6,4))

    plt.bar(
        train_counts.keys(),
        train_counts.values()
    )

    plt.title("Training Dataset Distribution")

    plt.xlabel("Class")

    plt.ylabel("Number of Images")

    plt.savefig(
        OUTPUT_DIR / "train_distribution.png"
    )

    plt.close()

    # --------------------------------------------------------
    # Plot test distribution
    # --------------------------------------------------------

    plt.figure(figsize=(6,4))

    plt.bar(
        test_counts.keys(),
        test_counts.values()
    )

    plt.title("Testing Dataset Distribution")

    plt.xlabel("Class")

    plt.ylabel("Number of Images")

    plt.savefig(
        OUTPUT_DIR / "test_distribution.png"
    )

    plt.close()

    # --------------------------------------------------------
    # Sample images
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        len(train_classes),
        4,
        figsize=(14, 6)
    )

    for row_idx, cls in enumerate(train_classes):

        class_path = TRAIN_DIR / cls

        image_files = [
            f for f in class_path.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        sample_images = image_files[:4]

        for col_idx, img_path in enumerate(sample_images):

            img = Image.open(img_path)

            ax = axes[row_idx, col_idx]

            ax.imshow(img)

            ax.set_title(cls)

            ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "sample_images.png"
    )

    plt.close()

    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print("\nEDA completed successfully")

    print(f"\nOutputs saved in: {OUTPUT_DIR}")

