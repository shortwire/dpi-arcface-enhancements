"""Synthetic end-to-end demo of the Chapter 3 combined loss on random embeddings.

No real dataset (LFW/CPLFW/IJB-C) is used here — this only demonstrates that the
combined DAAM + CWER + GPMA objective is differentiable and trainable end to end.
"""

import torch
import torch.nn as nn

from combined_loss import CombinedArcFaceLoss


class DummyBackbone(nn.Module):
    """Stand-in for the InsightFace backbone: maps a flat input to a 512-d embedding."""

    def __init__(self, input_dim=1024, embed_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 768),
            nn.ReLU(),
            nn.Linear(768, embed_dim),
        )

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(0)
    input_dim, embed_dim, num_classes = 1024, 512, 50
    batch_size, steps = 16, 20

    backbone = DummyBackbone(input_dim, embed_dim)
    criterion = CombinedArcFaceLoss(in_features=embed_dim, out_features=num_classes)

    optimizer = torch.optim.Adam(
        list(backbone.parameters()) + list(criterion.parameters()), lr=1e-3
    )

    for step in range(1, steps + 1):
        images = torch.randn(batch_size, input_dim)          # dummy "face crops"
        labels = torch.randint(0, num_classes, (batch_size,))

        embeddings = backbone(images)
        loss, parts = criterion(embeddings, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"step {step:02d} | total={loss.item():.4f} | {parts}")


if __name__ == "__main__":
    main()
