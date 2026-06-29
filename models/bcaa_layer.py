# models/bcaa_layer.py
# Behavior-Consistency-Aware Adaptive Aggregation
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class BCAALayer(MessagePassing):
    """
    BCAA Layer (paper Section 3.4)
    Eq. (8):  Temporal edge message
    Eq. (9):  Behavior consistency scoring
    Eq. (10): Temperature-modulated gating
    Eq. (11): Adaptive hard truncation
    Eq. (12): Structural attention coefficient
    Eq. (13): Joint weighted aggregation
    Eq. (14): Residual update
    """
    def __init__(self, in_channels, out_channels, time_dim, tau=1.0, drop_threshold=0.2):
        super().__init__(aggr='add', node_dim=0)

        # Eq. (9): W_q, W_k
        self.W_Q = nn.Linear(in_channels, out_channels)
        self.W_K = nn.Linear(in_channels + time_dim, out_channels)

        # Eq. (13): W_v
        self.W_V = nn.Linear(in_channels + time_dim, out_channels)

        # Eq. (9): w_s
        self.w_s = nn.Parameter(torch.empty(out_channels, 1))

        # Eq. (12): Split attention parameters
        self.a_q = nn.Parameter(torch.empty(out_channels, 1))
        self.a_k = nn.Parameter(torch.empty(out_channels, 1))

        # Eq. (14): W_self, LayerNorm
        self.W_self = nn.Linear(in_channels, out_channels)
        self.ln = nn.LayerNorm(out_channels)

        nn.init.xavier_uniform_(self.w_s)
        nn.init.xavier_uniform_(self.a_q)
        nn.init.xavier_uniform_(self.a_k)

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.tau = tau
        self.drop_threshold = drop_threshold

    def forward(self, x, edge_index, edge_time_emb):
        return self.propagate(edge_index, x=x, edge_time_emb=edge_time_emb)

    def message(self, x_i, x_j, edge_time_emb, index, ptr, size_i):
        # ---- Eq. (8): Temporal edge message ----
        m_vu = torch.cat([x_j, edge_time_emb], dim=-1)

        q_i = self.W_Q(x_i)
        k_j = self.W_K(m_vu)
        v_j = self.W_V(m_vu)

        # ---- Eq. (9): Behavior consistency scoring ----
        s_vu = self.leaky_relu((k_j * q_i).matmul(self.w_s))

        # ---- Eq. (10): Temperature-modulated gating ----
        beta_vu = torch.sigmoid(s_vu / self.tau)

        # ---- Eq. (11): Adaptive hard truncation ----
        if self.training:
            mask = (beta_vu > self.drop_threshold).float()
            beta_vu = beta_vu * mask

        # ---- Eq. (12): Structural attention coefficient ----
        # Split formulation: a^T[q; k] = a_q^T·q + a_k^T·k
        e_vu = self.leaky_relu(q_i.matmul(self.a_q) + k_j.matmul(self.a_k))
        alpha_vu = softmax(e_vu, index, ptr, size_i)

        # ---- Eq. (13): Joint weighted aggregation ----
        return (beta_vu * alpha_vu) * v_j

    def update(self, aggr_out, x):
        # ---- Eq. (14): Residual update ----
        out = self.W_self(x) + aggr_out
        out = self.ln(out)
        return F.relu(out)