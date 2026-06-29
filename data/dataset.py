# data/dataset.py
# DGraph-Fin data loading with out-degree normalization

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree
from torch_scatter import scatter_sum


def load_dgraph(filepath='dgraphfin.npz'):
    data = np.load(filepath)

    x = torch.tensor(data['x'], dtype=torch.float)
    y = torch.tensor(data['y'], dtype=torch.long)
    edge_index = torch.tensor(data['edge_index'], dtype=torch.long).T
    edge_timestamp = torch.tensor(data['edge_timestamp'], dtype=torch.float)
    num_nodes = x.size(0)

    # Masks (paper Section 4.1.1: 70/15/15)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    valid_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[data['train_mask']] = True
    valid_mask[data['valid_mask']] = True
    test_mask[data['test_mask']] = True

    valid_labels = (y == 0) | (y == 1)
    train_mask &= valid_labels
    valid_mask &= valid_labels
    test_mask &= valid_labels

    source_nodes = edge_index[0]

    # Out-degree normalization (paper Eq. 3)
    out_degree = degree(source_nodes, num_nodes, dtype=torch.float).unsqueeze(-1)
    mean_deg = out_degree.mean()
    std_deg = out_degree.std()
    out_degree_norm = (out_degree - mean_deg) / (std_deg + 1e-5)

    # Temporal frequency (paper Eq. 1)
    edge_time_norm = (edge_timestamp - edge_timestamp.min()) / \
                     (edge_timestamp.max() - edge_timestamp.min() + 1e-5)
    node_time_sum = scatter_sum(edge_time_norm, source_nodes, dim=0, dim_size=num_nodes)
    freq_val = out_degree.squeeze(-1) / (node_time_sum + 1.0)
    freq_val = freq_val.unsqueeze(-1)

    print(f"DGraph-Fin: 节点 {num_nodes}, 特征 {x.size(1)}, 边 {edge_index.size(1)}")
    print(f"训练集: {train_mask.sum()} | 验证集: {valid_mask.sum()} | 测试集: {test_mask.sum()}")

    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
        edge_time=edge_time_norm,
        out_degree=out_degree_norm,
        freq=freq_val,
        train_mask=train_mask,
        valid_mask=valid_mask,
        test_mask=test_mask
    )