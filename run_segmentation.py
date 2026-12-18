"""CLI script to run K-Means customer segmentation and generate visualizations."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.customer_segmentation import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    SEGMENT_RECOMMENDATIONS,
    train_and_segment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segment customers using K-Means clustering and generate plots."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the customer CSV dataset.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to save the trained K-Means model pickle.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save segmented CSV and visualization PNGs.",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=4,
        help="Number of customer clusters (default: 4).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_and_segment(
        dataset_path=args.dataset,
        model_path=args.model_out,
        output_dir=args.output_dir,
        n_clusters=args.clusters,
    )

    print(f"Segmented {result.n_customers} customers into {result.n_clusters} clusters.")
    print(f"Silhouette Score : {result.silhouette:.4f}")
    print(f"WCSS Inertia     : {result.inertia:.2f}\n")
    print("Customer Segment Summary:")
    print(result.segment_summary.to_string())
    print("\nMarketing Recommendations:")
    for segment in result.segment_summary.index:
        rec = SEGMENT_RECOMMENDATIONS.get(segment, "Tailored offers based on behavior.")
        print(f"  - {segment}: {rec}")
    print("\nSaved Files:")
    print(f"  - Model         : {result.model_path}")
    print(f"  - Segmented CSV : {result.segmented_csv_path}")
    for name, path in result.plot_paths.items():
        print(f"  - Plot ({name}): {path}")


if __name__ == "__main__":
    main()
