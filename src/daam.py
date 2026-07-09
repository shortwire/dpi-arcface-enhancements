"""Enhancement I (Gap I) — Difficulty-Adaptive Angular Margin, Equations (6)-(8)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DAAMLoss(nn.Module):
    """ArcFace-style loss with a per-sample margin m_i = m0 + lambda * (1 - cos(theta_y))."""

    def __init__(self, in_features, out_features, s=64.0, m0=0.50, lam=0.35, eps=1e-7):
        super().__init__()
        self.s = s
        self.m0 = m0
        self.lam = lam
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels):
        x = F.normalize(embeddings, dim=-1)
        w = F.normalize(self.weight, dim=-1)
        cos_theta = F.linear(x, w).clamp(-1.0 + self.eps, 1.0 - self.eps)

        cos_theta_y = cos_theta.gather(1, labels.view(-1, 1)).squeeze(1)
        theta_y = torch.acos(cos_theta_y)

        m_i = self.m0 + self.lam * (1.0 - cos_theta_y)          # Equation (7)
        cos_theta_y_margin = torch.cos(theta_y + m_i)            # cos(theta_y + m_i)

        logits = cos_theta.scatter(1, labels.view(-1, 1), cos_theta_y_margin.view(-1, 1))
        logits = logits * self.s
        return F.cross_entropy(logits, labels)                   # Equation (8)


if __name__ == "__main__":
    torch.manual_seed(0)
    batch, dim, classes = 8, 512, 50
    embeddings = torch.randn(batch, dim)
    labels = torch.randint(0, classes, (batch,))

    loss_fn = DAAMLoss(in_features=dim, out_features=classes)
    loss = loss_fn(embeddings, labels)
    print(f"DAAM loss (dummy batch): {loss.item():.4f}")
