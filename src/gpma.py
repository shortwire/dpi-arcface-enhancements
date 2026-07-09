"""Enhancement III (Gap III) — Geometry-Preserving Manifold Alignment, Equations (14)-(16)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GPMA(nn.Module):
    """EMA class prototypes with an angular-deviation penalty against distribution shift."""

    def __init__(self, num_classes, dim=512, gamma=0.999, mu=0.25):
        super().__init__()
        self.gamma = gamma
        self.mu = mu
        self.register_buffer("prototypes", F.normalize(torch.randn(num_classes, dim), dim=-1))

    @torch.no_grad()
    def update_prototypes(self, embeddings, labels):
        for c in labels.unique():
            mask = labels == c
            batch_mean = embeddings[mask].mean(dim=0)
            self.prototypes[c] = self.gamma * self.prototypes[c] + (1 - self.gamma) * batch_mean
            self.prototypes[c] = F.normalize(self.prototypes[c], dim=-1)   # Equation (14)

    def forward(self, embeddings, labels):
        p_y = self.prototypes[labels]
        cos_sim = F.cosine_similarity(embeddings, p_y, dim=-1)
        return self.mu * torch.mean(1.0 - cos_sim)                        # Equation (15)


if __name__ == "__main__":
    torch.manual_seed(0)
    batch, dim, classes = 8, 512, 50
    embeddings = F.normalize(torch.randn(batch, dim), dim=-1)
    labels = torch.randint(0, classes, (batch,))

    gpma = GPMA(num_classes=classes, dim=dim)
    gpma.update_prototypes(embeddings.detach(), labels)
    loss = gpma(embeddings, labels)
    print(f"GPMA loss (dummy batch): {loss.item():.4f}")                  # Equation (16) combines this with ArcFace
