"""
The CNN that every clinic trains and the server averages together.

It's just a small convnet - we're using MNIST as a stand-in for dental images,
so there's no need for anything heavy here. The whole point of the project is
the federated bit, not the model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """2 conv layers + 2 fully connected layers. Takes a 1x28x28 image, spits
    out 10 numbers (one per digit)."""

    def __init__(self):
        super().__init__()

        # two conv layers, 5x5 filters
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)  # same pool reused after each conv

        # after both conv+pool blocks a 28x28 image ends up as 64 maps of 4x4,
        # so that's 64*4*4 = 1024 values going into the first linear layer.
        # (28 -> 24 -> 12 -> 8 -> 4 if you follow the conv/pool sizes through)
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)  # flatten everything except the batch dim
        x = F.relu(self.fc1(x))
        x = self.fc2(x)  # leave these as raw logits, the loss handles softmax
        return x
