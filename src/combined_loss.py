"""Section 3.5 — Combined Enhancement Framework, Equation (17).

L_combined = L_DAAM(x~) + L_sparse + L_GPMA(x~)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from cwer import CWER
from gpma import GPMA


class CombinedArcFaceLoss(nn.Module):
    """Applies CWER re-weighting first, then DAAM's adaptive margin and GPMA's prototype penalty on x~."""

    def __init__(self, in_features, out_features, s=64.0, m0=0.50, lam=0.35,
                 beta=0.01, gamma=0.999, mu=0.25, eps=1e-7):
        super().__init__()
        self.eps = eps
        self.s = s
        self.m0 = m0
        self.lam = lam

        self.cwer = CWER(dim=in_features, beta=beta)
        self.gpma = GPMA(num_classes=out_features, dim=in_features, gamma=gamma, mu=mu)
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels):
        x_tilde, w = self.cwer(embeddings)

        wn = F.normalize(self.weight, dim=-1)
        cos_theta = F.linear(x_tilde, wn).clamp(-1.0 + self.eps, 1.0 - self.eps)
        cos_theta_y = cos_theta.gather(1, labels.view(-1, 1)).squeeze(1)
        theta_y = torch.acos(cos_theta_y)
        m_i = self.m0 + self.lam * (1.0 - cos_theta_y)
        cos_theta_y_margin = torch.cos(theta_y + m_i)
        logits = cos_theta.scatter(1, labels.view(-1, 1), cos_theta_y_margin.view(-1, 1)) * self.s
        daam_loss = F.cross_entropy(logits, labels)

        sparse_loss = self.cwer.sparsity_loss(w)

        self.gpma.update_prototypes(x_tilde.detach(), labels)
        gpma_loss = self.gpma(x_tilde, labels)

        total = daam_loss + sparse_loss + gpma_loss                # Equation (17)
        return total, {
            "daam": daam_loss.item(),
            "sparse": sparse_loss.item(),
            "gpma": gpma_loss.item(),
        }


if __name__ == "__main__":
    torch.manual_seed(0)
    batch, dim, classes = 8, 512, 50
    embeddings = torch.randn(batch, dim)
    labels = torch.randint(0, classes, (batch,))

    loss_fn = CombinedArcFaceLoss(in_features=dim, out_features=classes)
    total, parts = loss_fn(embeddings, labels)
    print(f"Combined loss (dummy batch): {total.item():.4f} | parts={parts}")
