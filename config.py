# config.py
# Configuration for ConAda-GNN (DGraph-Fin)

import torch

class Config:
    # Dataset 
    dataset = 'dgraphfin'
    data_path = 'dgraphfin.npz'
    raw_feat_dim = 17

    # Model Architecture
    ctx_dim = 32
    hidden_dim = 128
    time_dim = 16
    num_layers = 2

    # BCAA Hyperparameters
    tau = 1.0
    rho = 0.2

    # Training 
    lr = 5e-5
    weight_decay = 1e-5
    gamma = 2.0
    batch_size = 2048
    num_neighbors = [25, 10]
    epochs = 300
    num_runs = 5

    # System 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = True
    seed = 42

config = Config()