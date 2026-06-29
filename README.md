## Note

**This is the official implementation of a paper currently under review.**
The code will be updated with the final paper version upon publication.

---

# ConAda-GNN: Context-Aware Behavior-Consistency Adaptive Aggregation for Temporal Financial Graphs

Official PyTorch implementation of the paper:

**"Never judge a fraud by its disguised neighbors: context-aware behavior-consistency adaptive aggregation for temporal financial graphs"**

---

## Overview

ConAda-GNN is a graph neural network framework for financial fraud detection that addresses three key challenges:

- **Fine-grained contextual behavioral modeling** at the node level
- **Feature dilution** caused by camouflaged connections that violate homophily assumptions
- **Extreme class imbalance** in dynamic transaction networks

### Core Modules

| Module | Description | Paper Section |
|--------|-------------|---------------|
| Context Encoding | Temporal-frequency encoding via exponential decay response + structural diffusion encoding via relative out-degree + low-rank bilinear attention fusion | Sec 3.3 |
| BCAA Layer | Behavior-Consistency-Aware Adaptive Aggregation with temperature-modulated gating and adaptive hard truncation | Sec 3.4 |
| Prediction Head | MLP with Focal Loss for imbalanced classification | Sec 3.5 |

---

## Repository Structure

```bash
ConAda-GNN/
├── README.md # This file
├── requirements.txt # Dependencies
├── LICENSE # MIT License
├── .gitignore # Git ignore rules
├── config.py # Configuration
├── main.py # Training entry point
├── data/
│ ├── init.py
│ ├── dataset.py # DGraph-Fin loader (Sec 4.1.1)
│ └── .gitkeep # Placeholder for dataset
├── models/
│ ├── init.py
│ ├── context_encoding.py # Sec 3.3
│ ├── bcaa_layer.py # Sec 3.4
│ └── conada_gnn.py # Sec 3: Full model
└── utils/
│ ├── init.py
│ └── metrics.py # Evaluation metrics (Sec 4.1.3)
```

---

## Dataset

The dataset is **not included** in this repository.

Download **DGraph-Fin** from the [https://dgraph.xinye.com/] and place it in the `data/` directory:

```bash
ConAda-GNN/
└── data/
    └── dgraphfin.npz          # ← Place dataset here

```
PyTorch Geometric 内置支持: torch_geometric.datasets.DGraphFin
The dataset contains approximately 3.7M nodes and 4.3M timestamped directed edges, with fraudsters accounting for 1.28%.

---

## Requirements

```bash
pip install -r requirements.txt
```

---

## Training

```bash
python main.py
```
---

## License

MIT

---

## Citation

If you find this code useful, please cite our paper:

```bibtex
@article{conada2026,
  title={Never judge a fraud by its disguised neighbors: context-aware behavior-consistency adaptive aggregation for temporal financial graphs},
  author={Zixi Teng},
  note={Under Review},
  year={2026}
}
```
