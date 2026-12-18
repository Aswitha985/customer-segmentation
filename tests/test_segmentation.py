"""Unit tests for K-Means customer segmentation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.customer_segmentation import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    load_customer_data,
    predict_customer_segment,
    train_and_segment,
)


class TestCustomerSegmentation(unittest.TestCase):
    def test_load_customer_data_has_required_columns(self) -> None:
        df = load_customer_data(DEFAULT_DATASET_PATH)
        self.assertGreaterEqual(len(df), 100)
        for col in FEATURE_COLUMNS:
            self.assertIn(col, df.columns)

    def test_train_and_segment_generates_outputs_and_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_path = tmp / "kmeans.pkl"
            out_dir = tmp / "outputs"

            result = train_and_segment(
                dataset_path=DEFAULT_DATASET_PATH,
                model_path=model_path,
                output_dir=out_dir,
                n_clusters=4,
            )

            self.assertTrue(model_path.exists())
            self.assertTrue(result.segmented_csv_path.exists())
            for plot_path in result.plot_paths.values():
                self.assertTrue(plot_path.exists())
            self.assertGreater(result.silhouette, 0.4)

            high_val = predict_customer_segment(105, 88, 15, model_path=model_path)
            self.assertEqual(high_val.segment, "High-Value (High-Spenders)")

            occasional = predict_customer_segment(92, 15, 2, model_path=model_path)
            self.assertEqual(occasional.segment, "Occasional Buyers")

            budget = predict_customer_segment(28, 32, 6, model_path=model_path)
            self.assertEqual(budget.segment, "Low-Value (Budget-Shoppers)")

    def test_predict_rejects_invalid_spending_score(self) -> None:
        with self.assertRaises(ValueError):
            predict_customer_segment(50, 150, 5)


if __name__ == "__main__":
    unittest.main()
