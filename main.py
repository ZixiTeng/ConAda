# main.py
# Training entry for ConAda-GNN on DGraph-Fin

import os
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import NeighborLoader
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score

from config import config
from data.dataset import load_dgraph
from models.conada_gnn import ConAdaGNN
from utils.metrics import safe_metric

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
device = config.device


def train_single_run(data, run_id):
    """Single training run with NeighborLoader (paper Section 4.1.3)"""
    model = ConAdaGNN(
        raw_feat_dim=config.raw_feat_dim,
        ctx_dim=config.ctx_dim,
        hidden_dim=config.hidden_dim,
        time_dim=config.time_dim,
        num_layers=config.num_layers,
        tau=config.tau,
        drop_threshold=config.rho
    ).to(device)

    num_neg = (data.y[data.train_mask] == 0).sum().item()
    num_pos = (data.y[data.train_mask] == 1).sum().item()
    pos_weight = torch.tensor([num_neg / max(num_pos, 1)], device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=config.use_amp)

    train_loader = NeighborLoader(
        data,
        num_neighbors=config.num_neighbors,
        batch_size=config.batch_size,
        input_nodes=data.train_mask,
        shuffle=True,
        num_workers=0,
        persistent_workers=False
    )

    best_val_auc = 0.0
    best_test = {'auc': 0.0, 'ap': 0.0, 'recall': 0.0}

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=config.use_amp):
                out = model(batch.x, batch.freq, batch.out_degree,
                            batch.edge_index, batch.edge_time)
                seed_mask = torch.arange(batch.batch_size, device=device)
                logits = out[seed_mask]
                labels = batch.y[seed_mask].float()

                # Focal Loss (paper Eq. 17)
                alpha_t = torch.where(
                    labels == 1,
                    pos_weight,
                    torch.tensor(1.0, device=device)
                )
                bce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
                pt = torch.exp(-bce)
                focal = alpha_t * (1 - pt) ** config.gamma * bce
                loss = focal.mean()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)

        if epoch % 5 == 0:
            model.eval()
            torch.cuda.empty_cache()
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=config.use_amp):
                out_eval = model(data.x, data.freq, data.out_degree,
                                 data.edge_index, data.edge_time)
                prob_eval = torch.sigmoid(out_eval).float().cpu().numpy()

            val_prob = prob_eval[data.valid_mask.cpu().numpy()]
            val_labels = data.y[data.valid_mask].cpu().numpy()
            val_auc = safe_metric(val_labels, val_prob, roc_auc_score)

            test_prob = prob_eval[data.test_mask.cpu().numpy()]
            test_labels = data.y[data.test_mask].cpu().numpy()
            test_auc = safe_metric(test_labels, test_prob, roc_auc_score)
            test_ap = safe_metric(test_labels, test_prob, average_precision_score)
            test_recall = recall_score(test_labels, (test_prob >= 0.5).astype(int), zero_division=0)

            print(f"Run {run_id} Epoch {epoch:03d} | Loss: {avg_loss:.4f} | "
                  f"Val AUC: {val_auc:.4f} | Test AUC: {test_auc:.4f} | AP: {test_ap:.4f} | Recall: {test_recall:.4f}")

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_test = {'auc': test_auc, 'ap': test_ap, 'recall': test_recall}

    return best_test


def main():
    print(f"lr={config.lr}, tau={config.tau}, rho={config.rho}, gamma={config.gamma}")

    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    data = load_dgraph(config.data_path).to(device)

    all_results = []
    for run in range(1, config.num_runs + 1):
        print(f"\n{'='*20} Run {run}/{config.num_runs} {'='*20}")
        torch.cuda.empty_cache()
        gc.collect()

        result = train_single_run(data, run)
        all_results.append(result)

        print(f"--> Run {run}: AUC={result['auc']*100:.2f}%, AP={result['ap']*100:.2f}%, Recall={result['recall']*100:.2f}%")

        torch.cuda.empty_cache()
        gc.collect()

    aucs = [r['auc'] for r in all_results]
    aps = [r['ap'] for r in all_results]
    recalls = [r['recall'] for r in all_results]


    print(f"Test AUC:    {np.mean(aucs)*100:.2f}% ± {np.std(aucs)*100:.2f}%")
    print(f"Test AP:     {np.mean(aps)*100:.2f}% ± {np.std(aps)*100:.2f}%")
    print(f"Test Recall: {np.mean(recalls)*100:.2f}% ± {np.std(recalls)*100:.2f}%")


if __name__ == '__main__':
    main()