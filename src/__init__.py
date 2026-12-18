"""Customer segmentation package using K-Means clustering."""

from .customer_segmentation import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    FEATURE_COLUMNS,
    CustomerSegmentPrediction,
    SegmentationResult,
    compute_elbow_metrics,
    load_customer_data,
    load_segmentation_model,
    predict_customer_segment,
    train_and_segment,
)

__all__ = [
    "CustomerSegmentPrediction",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_OUTPUT_DIR",
    "FEATURE_COLUMNS",
    "SegmentationResult",
    "compute_elbow_metrics",
    "load_customer_data",
    "load_segmentation_model",
    "predict_customer_segment",
    "train_and_segment",
]
