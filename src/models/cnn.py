import torch
import torch.nn as nn


class SimpleCNN(nn.Module):

    def __init__(self, num_classes=2):

        super(SimpleCNN, self).__init__()

        # --------------------------------------------------------
        # FEATURE EXTRACTOR
        # --------------------------------------------------------

        self.features = nn.Sequential(

            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # --------------------------------------------------------
        # FULLY CONNECTED CLASSIFIER
        # --------------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(128 * 28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = x.view(x.size(0), -1)  # flatten

        x = self.classifier(x)

        return x