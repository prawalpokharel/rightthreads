"""Train a small convolutional network on the CPU, with a DataLoader.

The images are made up: noisy stripes, and the network has to name their
direction. Two worker processes draw them while the training goes on.
"""

from __future__ import annotations

import argparse
import math

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

CLASSES = 8
SIDE = 48
BATCH = 64


class Stripes(Dataset):
    def __init__(self, count: int, seed: int) -> None:
        self.count = count
        self.seed = seed
        self.down, self.across = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        random = torch.Generator().manual_seed(self.seed + index)
        label = int(torch.randint(CLASSES, (1,), generator=random))
        width, shift, contrast = torch.rand(3, generator=random).tolist()
        angle = math.pi * label / CLASSES
        place = self.across * math.cos(angle) + self.down * math.sin(angle)
        stripes = torch.sin(place * (0.4 + 0.6 * width) + 2 * math.pi * shift)
        noise = torch.randn(3, SIDE, SIDE, generator=random)
        return (0.3 + 0.7 * contrast) * stripes + noise, label


def network() -> nn.Sequential:
    layers: list[nn.Module] = []
    before = 3
    for channels in (32, 64, 128):
        for _ in range(2):
            layers += [
                nn.Conv2d(before, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
            ]
            before = channels
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(before, CLASSES))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--images", type=int, default=6_400, help="images in the training set")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(0)
    model = network()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    training = DataLoader(
        Stripes(args.images, seed=0), BATCH, shuffle=True, num_workers=2, persistent_workers=True
    )
    test = DataLoader(Stripes(1_024, seed=10**9), BATCH, num_workers=2)

    for _ in range(args.epochs):
        model.train()
        for images, labels in training:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        right = sum(int((model(images).argmax(dim=1) == labels).sum()) for images, labels in test)
    print(f"{args.epochs * len(training)} steps, test accuracy {right / len(test.dataset):.3f}")


if __name__ == "__main__":
    main()
