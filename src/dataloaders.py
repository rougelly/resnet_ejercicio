from torchvision import datasets
from torch.utils.data import DataLoader, random_split
from pathlib import Path


def create_dataloaders(config, train_transform, test_transform):

    root = Path(config["data"]["root"])

    train_path = root / config["data"]["train_dir"]
    test_path = root / config["data"]["test_dir"]

    print(f"Train path: {train_path}")
    print(f"Test path: {test_path}")

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    full_train_dataset = datasets.ImageFolder(
        root=str(train_path),
        transform=train_transform
    )

    test_dataset = datasets.ImageFolder(
        root=str(test_path),
        transform=test_transform
    )

    # --------------------------------------------------------
    # TRAIN / VAL SPLIT
    # --------------------------------------------------------

    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size]
    )
    print(train_dataset.dataset.class_to_idx)
    # --------------------------------------------------------
    # DATALOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False
    )

    return train_loader, val_loader, test_loader