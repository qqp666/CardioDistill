"""Training loops, dual cross-lead distillation loss, and evaluation metrics."""

from cardiodistill.training.distillation import (
    ConfidenceGatedDualKDLoss,
    evaluate_model,
    set_seed,
    train_model,
)
from cardiodistill.training.metrics import (
    benchmark_cpu_latency_ms,
    compute_multilabel_ece,
    compute_multilabel_metrics,
    count_parameters,
    find_optimal_thresholds,
)

__all__ = [
    "ConfidenceGatedDualKDLoss",
    "benchmark_cpu_latency_ms",
    "compute_multilabel_ece",
    "compute_multilabel_metrics",
    "count_parameters",
    "evaluate_model",
    "find_optimal_thresholds",
    "set_seed",
    "train_model",
]
