# model_fuzconv.py

import torch.nn as nn
import torch.nn.functional as F


class FuzConvNet(nn.Module):
    def __init__(self, in_channels=1 + 3 + 1, num_classes=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.mean(dim=(2, 3))  # global avg pool
        x = self.fc(x)
        return x
