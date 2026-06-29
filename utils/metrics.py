# utils/metrics.py
# Safe evaluation metrics

import numpy as np

def safe_metric(labels, probs, metric_func):
    """Safely compute metric with fallback for single-class scenarios"""
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs).astype(float)

    mask = (labels == 0) | (labels == 1)
    labels = labels[mask]
    probs = probs[mask]

    if len(np.unique(labels)) < 2:
        return 0.5 if metric_func.__name__ == 'roc_auc_score' else 0.0

    return metric_func(labels, probs)