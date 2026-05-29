import os
import cv2
import torch
import numpy as np

import matplotlib.pyplot as plt

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# ============================================================
# TARGET LAYER (SIMPLE Y ROBUSTO)
# ============================================================

def get_target_layer(model, layer_name):

    # Unwrap si el modelo está encapsulado (ResNetModel wrapper)
    if hasattr(model, "model"):
        model = model.model

    modules = dict(model.named_modules())

    if layer_name in modules:
        return modules[layer_name]

    raise ValueError(f"Layer '{layer_name}' not found in model")


# ============================================================
# GRADCAM MAIN RUNNER
# ============================================================

def run_gradcam(model, test_loader, config, device):

    exp_name = config["experiment_name"]
    save_dir = f"outputs/{exp_name}/gradcam"
    os.makedirs(save_dir, exist_ok=True)

    # ========================================================
    # LAYER OBLIGATORIA (SIN AUTO)
    # ========================================================

    layer_name = config["gradcam_target_layer"]

    target_layer = get_target_layer(model, layer_name)

    cam = GradCAM(
        model=model,
        target_layers=[target_layer]
    )

    model.eval()

    print(f"[Grad-CAM] Using layer: {layer_name}")

    count = 0
    max_samples = config.get("gradcam_samples", 10)

    # ========================================================
    # INFERENCE LOOP
    # ========================================================

    for images, labels in test_loader:

        for i in range(images.size(0)):

            # ----------------------------------------------------
            # INPUT
            # ----------------------------------------------------
            img_tensor = images[i].unsqueeze(0).to(device)
            img_tensor.requires_grad = True

            label = labels[i].item()

            targets = [ClassifierOutputTarget(label)]

            # ----------------------------------------------------
            # GRADCAM
            # ----------------------------------------------------
            grayscale_cam = cam(
                input_tensor=img_tensor,
                targets=targets
            )[0]

            # ----------------------------------------------------
            # IMAGE PROCESSING
            # ----------------------------------------------------
            img = images[i].permute(1, 2, 0).cpu().numpy()
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)

            # ----------------------------------------------------
            # OVERLAY
            # ----------------------------------------------------
            visualization = show_cam_on_image(
                img,
                grayscale_cam,
                use_rgb=True
            )

            # ----------------------------------------------------
            # SAVE IMAGE
            # ----------------------------------------------------
            save_path = os.path.join(save_dir, f"gradcam_{count}.png")

            cv2.imwrite(
                save_path,
                cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
            )

            count += 1

            if count >= max_samples:
                print(f"[Grad-CAM] Saved {count} images in {save_dir}")
                return