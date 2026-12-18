"""CLI script to predict the segment of a new customer."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.customer_segmentation import DEFAULT_MODEL_PATH, predict_customer_segment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the customer segment for a new customer."
    )
    parser.add_argument("--income", type=float, default=None, help="Annual income in $k (e.g., 85).")
    parser.add_argument("--spending", type=float, default=None, help="Spending score from 1 to 100.")
    parser.add_argument("--visits", type=float, default=None, help="Monthly visit frequency (e.g., 12).")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the trained K-Means model pickle.",
    )
    return parser.parse_args()


def _prompt_float(label: str) -> float:
    while True:
        raw = input(f"  {label}: ").strip()
        try:
            return float(raw)
        except ValueError:
            print("    Please enter a valid number.")


def main() -> None:
    args = parse_args()
    if args.income is not None and args.spending is not None and args.visits is not None:
        income, spending, visits = args.income, args.spending, args.visits
    else:
        print("Enter new customer details:")
        income = args.income if args.income is not None else _prompt_float("Annual Income ($k, e.g. 85)")
        spending = (
            args.spending if args.spending is not None else _prompt_float("Spending Score (1-100)")
        )
        visits = (
            args.visits if args.visits is not None else _prompt_float("Visits per Month (e.g. 12)")
        )

    result = predict_customer_segment(
        annual_income_k=income,
        spending_score=spending,
        visit_frequency=visits,
        model_path=args.model,
    )

    print("\n--- Customer Segment Prediction ---")
    print(f"Predicted Segment : {result.segment}")
    print(f"Cluster ID        : {result.cluster_id}")
    print(f"Recommended Offer : {result.recommendation}")


if __name__ == "__main__":
    main()
