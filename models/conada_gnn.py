# models/conada_gnn.py
# ConAda-GNN: Complete Model

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from .context_encoding import TimeEncoder, ContextEncoder
from .bcaa_layer import BCAALayer


class ConAdaGNN(nn.Module):
    """
    ConAda-GNN (paper Section 3)
    1. Context Encoding Module (Section 3.3)
    2. L layers of BCAA (Section 3.4)
    3. MLP Prediction Head (Section 3.5)
    """
    def __init__(self, raw_feat_dim, ctx_dim, hidden_dim, time_dim, num_layers=2,
                 use_context=True, use_bcaa=True, use_threshold=True,
                 tau=1.0, drop_threshold=0.2):
        super().__init__()
        self.use_context = use_context
        self.time_encoder = TimeEncoder(time_dim)

        if use_context:
            self.context_encoder = ContextEncoder(raw_feat_dim, ctx_dim)
            in_dim = ctx_dim  # h_0 dimension is ctx_dim (Eq. 7)
        else:
            in_dim = raw_feat_dim

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            if use_bcaa:
                layer = BCAALayer(
                    in_dim, hidden_dim, time_dim,
                    tau=tau,
                    drop_threshold=drop_threshold if use_threshold else 0.0
                )
            else:
                layer = GATConv(in_dim, hidden_dim, heads=1, concat=False)
            self.layers.append(layer)
            in_dim = hidden_dim

        # Prediction head (Section 3.5, Eq. 15)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x_raw, freq_val, out_degree_val, edge_index, edge_time):
        # ---- Section 3.3: Context Encoding ----
        if self.use_context:
            h = self.context_encoder(x_raw, freq_val, out_degree_val)
        else:
            h = x_raw

        # Temporal edge embedding
        time_emb = self.time_encoder(edge_time.unsqueeze(-1))

        # ---- Section 3.4: L layers of BCAA ----
        for layer in self.layers:
            if isinstance(layer, BCAALayer):
                h = layer(h, edge_index, time_emb)
            else:
                h = layer(h, edge_index)
            h = F.dropout(h, p=0.3, training=self.training)

        # ---- Section 3.5: Prediction ----
        out = self.predictor(h)
        return out.squeeze(-1)