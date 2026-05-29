import torch
import torch.nn as nn
import torchvision.models as models


class ResNetModel(nn.Module):

    def __init__(self, num_classes=2, pretrained=True, freeze_backbone=True):

        super(ResNetModel, self).__init__()

        # --------------------------------------------------------
        # LOAD PRETRAINED RESNET50
        # --------------------------------------------------------

        self.backbone = models.resnet50(pretrained=pretrained)

        # --------------------------------------------------------
        # FREEZE BACKBONE (opcional para baseline)
        # --------------------------------------------------------

        if freeze_backbone:

            for param in self.backbone.parameters():
                param.requires_grad = False

        # --------------------------------------------------------
        # REPLACE CLASSIFIER
        # --------------------------------------------------------

        in_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Sequential(

            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        return self.backbone(x)