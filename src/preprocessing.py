from torchvision import transforms

def get_transforms(config):

    image_size = config.get("image_size", 224)
    augmentation = config.get("augmentation", False)

    # --------------------------------------------------------
    # BASIC TRANSFORM
    # --------------------------------------------------------

    basic_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # --------------------------------------------------------
    # AUGMENTATION TRANSFORM
    # --------------------------------------------------------

    augmented_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),

        transforms.RandomHorizontalFlip(
            p=0.5 if config.get("horizontal_flip", False) else 0
        ),

        transforms.RandomRotation(
            config.get("rotation", 0)
        ),

        transforms.ColorJitter(
            brightness=config.get("brightness", 0.0),
            contrast=config.get("contrast", 0.0)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # --------------------------------------------------------
    # TEST TRANSFORM (SIEMPRE SIN AUGMENTATION)
    # --------------------------------------------------------

    test_transform = basic_transform

    if augmentation:
        train_transform = augmented_transform
    else:
        train_transform = basic_transform

    return train_transform, test_transform