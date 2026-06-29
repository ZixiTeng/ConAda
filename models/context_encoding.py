# models/context_encoding.py
# Context Encoding Module

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEncoder(nn.Module):
    def __init__(self, out_channels):
        super().__init__()
        self.w = nn.Linear(1, out_channels)

    def forward(self, t):
        return torch.cos(self.w(t))


class ContextEncoder(nn.Module):
    """
    Context Encoding Module (paper Section 3.3)
    Eq. (1-2): Temporal-frequency encoding
    Eq. (3-4): Relative out-degree encoding
    Eq. (5-6): Low-rank bilinear attention fusion
    Eq. (7): h_0 = W_x * x + W_c * h_ctx
    """
    def __init__(self, raw_feat_dim, ctx_dim):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.tensor([0.0]))

        # Eq. (2): MLP_f
        self.mlp_f = nn.Sequential(
            nn.Linear(1, ctx_dim),
            nn.BatchNorm1d(ctx_dim),
            nn.ReLU()
        )

        # Eq. (4): MLP_d
        self.mlp_d = nn.Sequential(
            nn.Linear(1, ctx_dim),
            nn.BatchNorm1d(ctx_dim),
            nn.ReLU()
        )

        # Eq. (5): Low-rank projection matrices
        self.U = nn.Linear(ctx_dim, ctx_dim, bias=False)
        self.V = nn.Linear(ctx_dim, ctx_dim, bias=False)

        # Eq. (6): Fusion MLP
        self.mlp_fuse = nn.Sequential(
            nn.Linear(ctx_dim * 3, ctx_dim),
            nn.BatchNorm1d(ctx_dim),
            nn.ReLU()
        )

        # Eq. (7): Linear fusion
        self.W_x = nn.Linear(raw_feat_dim, ctx_dim, bias=False)
        self.W_c = nn.Linear(ctx_dim, ctx_dim, bias=False)

    def forward(self, x_raw, freq_val, out_degree_norm):
        # ---- Eq. (1-2): Temporal-frequency encoding ----
        delta_t = torch.clamp(1.0 / (freq_val + 1e-5), max=10.0)
        alpha = torch.exp(self.log_alpha)
        time_decay = torch.exp(-alpha * delta_t)
        f_u = self.mlp_f(time_decay)

        # ---- Eq. (3-4): Relative out-degree encoding ----
        h_d_u = self.mlp_d(out_degree_norm)

        # ---- Eq. (5): Low-rank interactive term ----
        I_u = self.U(f_u) * self.V(h_d_u)

        # ---- Eq. (6): Context representation ----
        h_ctx = self.mlp_fuse(torch.cat([f_u, h_d_u, I_u], dim=-1))

        # ---- Eq. (7): Context-enhanced initial representation ----
        h_0 = self.W_x(x_raw) + self.W_c(h_ctx)
        return h_0