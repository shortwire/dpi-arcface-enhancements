"""Enhancement II (Gap II) — Channel-Weighted Embedding Regularisation, Equations (9)-(13)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CWER(nn.Module):
    """Learnable per-dimension importance weights applied before re-normalisation."""

    def __init__(self, dim=512, beta=0.01):
        super().__init__()
        self.beta = beta
        self.alpha = nn.Parameter(torch.zeros(dim))               # sigmoid(0) = 0.5 at init

    def weights(self):
        return torch.sigmoid(self.alpha)                          # Equation (9)

    def forward(self, x):
        w = self.weights()
        weighted = w * x
        x_tilde = F.normalize(weighted, dim=-1)                    # Equation (10)
        return x_tilde, w

    def sparsity_loss(self, w):
        return self.beta * torch.mean(w * (1.0 - w))               # Equation (12)


class CWERLoss(nn.Module):
    """Combines CWER re-weighting with the fixed-margin ArcFace loss (Equation 11) and Lsparse."""

    def __init__(self, in_features, out_features, s=64.0, m=0.50, beta=0.01, eps=1e-7):
        super().__init__()
        self.cwer = CWER(dim=in_features, beta=beta)
        self.s = s
        self.m = m
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels):
        x_tilde, w = self.cwer(embeddings)
        wn = F.normalize(self.weight, dim=-1)
        cos_theta = F.linear(x_tilde, wn).clamp(-1.0 + self.eps, 1.0 - self.eps)

        cos_theta_y = cos_theta.gather(1, labels.view(-1, 1)).squeeze(1)
        theta_y = torch.acos(cos_theta_y)
        cos_theta_y_margin = torch.cos(theta_y + self.m)

        logits = cos_theta.scatter(1, labels.view(-1, 1), cos_theta_y_margin.view(-1, 1))
        logits = logits * self.s

        ce = F.cross_entropy(logits, labels)                       # Equation (11)
        sparse = self.cwer.sparsity_loss(w)                         # Equation (12)
        return ce + sparse, {"ce": ce.item(), "sparse": sparse.item()}   # Equation (13)


if __name__ == "__main__":
    torch.manual_seed(0)
    batch, dim, classes = 8, 512, 50
    embeddings = torch.randn(batch, dim)
    labels = torch.randint(0, classes, (batch,))

    loss_fn = CWERLoss(in_features=dim, out_features=classes)
    total, parts = loss_fn(embeddings, labels)
    print(f"CWER total loss (dummy batch): {total.item():.4f} | parts={parts}")
