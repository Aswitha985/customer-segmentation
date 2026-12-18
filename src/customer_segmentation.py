"""Core data loading, K-Means clustering, visualization, and inference logic."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "customers.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "kmeans_segmentation.pkl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

FEATURE_COLUMNS = ["annual_income_k", "spending_score", "visit_frequency"]

SEGMENT_RECOMMENDATIONS: dict[str, str] = {
    "High-Value (High-Spenders)": (
        "VIP loyalty rewards, early product access, and exclusive bundle offers."
    ),
    "Medium-Value (Regular Shoppers)": (
        "Personalized cross-sell recommendations and seasonal points multipliers."
    ),
    "Low-Value (Budget-Shoppers)": (
        "Value packs, discount coupons, and price-drop alerts on essentials."
    ),
    "Occasional Buyers": (
        "Win-back email campaigns, limited-time welcome-back vouchers, and reminders."
    ),
}


@dataclass(frozen=True)
class SegmentationResult:
    """Summary of K-Means clustering, evaluation metrics, and generated outputs."""

    model_path: Path
    segmented_csv_path: Path
    plot_paths: dict[str, Path]
    n_customers: int
    n_clusters: int
    silhouette: float
    inertia: float
    segment_summary: pd.DataFrame
    elbow_metrics: pd.DataFrame


@dataclass(frozen=True)
class CustomerSegmentPrediction:
    """Predicted customer segment and personalized marketing recommendation."""

    cluster_id: int
    segment: str
    recommendation: str
    features: dict[str, float]


def load_customer_data(csv_path: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load and validate the customer dataset CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")

    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    return df


def compute_elbow_metrics(
    X_scaled: pd.DataFrame | object,
    k_min: int = 2,
    k_max: int = 8,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute K-Means inertia (WCSS) and silhouette scores across a range of k."""
    rows: list[dict[str, float | int]] = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        rows.append({"k": k, "inertia": round(float(km.inertia_), 2), "silhouette": round(sil, 4)})
    return pd.DataFrame(rows)


def _rank_score(series: pd.Series) -> pd.Series:
    """Normalize a centroid column to [0, 1] for deterministic segment ranking."""
    span = series.max() - series.min()
    if span == 0:
        return pd.Series(0.5, index=series.index)
    return (series - series.min()) / span


def assign_segment_labels(centers_df: pd.DataFrame) -> dict[int, str]:
    """Map numeric cluster IDs to human-readable business segment names."""
    n_clusters = len(centers_df)
    value_score = (
        _rank_score(centers_df["annual_income_k"])
        + _rank_score(centers_df["spending_score"])
        + _rank_score(centers_df["visit_frequency"])
    )

    if n_clusters == 3:
        ordered = list(value_score.sort_values().index)
        return {
            int(ordered[0]): "Low-Value (Budget-Shoppers)",
            int(ordered[1]): "Medium-Value (Regular Shoppers)",
            int(ordered[2]): "High-Value (High-Spenders)",
        }

    if n_clusters == 4:
        remaining = set(centers_df.index)
        high_id = int(value_score.idxmax())
        remaining.remove(high_id)

        occasional_id = int(centers_df.loc[list(remaining), "visit_frequency"].idxmin())
        remaining.remove(occasional_id)

        low_id = int(centers_df.loc[list(remaining), "annual_income_k"].idxmin())
        remaining.remove(low_id)

        medium_id = int(next(iter(remaining)))
        return {
            high_id: "High-Value (High-Spenders)",
            medium_id: "Medium-Value (Regular Shoppers)",
            low_id: "Low-Value (Budget-Shoppers)",
            occasional_id: "Occasional Buyers",
        }

    ordered = list(value_score.sort_values(ascending=False).index)
    return {int(cid): f"Segment {rank + 1}" for rank, cid in enumerate(ordered)}


def _save_elbow_plot(elbow_df: pd.DataFrame, output_path: Path) -> None:
    """Plot inertia (Elbow Method) and silhouette score side-by-side."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.lineplot(data=elbow_df, x="k", y="inertia", marker="o", ax=axes[0], color="#1f77b4")
    axes[0].set_title("Elbow Method (WCSS Inertia)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")

    sns.lineplot(data=elbow_df, x="k", y="silhouette", marker="s", ax=axes[1], color="#2ca02c")
    axes[1].set_title("Silhouette Score by k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_segments_scatter(
    df_segmented: pd.DataFrame,
    centers_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot customer clusters by Annual Income vs. Spending Score."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.scatterplot(
        data=df_segmented,
        x="annual_income_k",
        y="spending_score",
        hue="segment",
        size="visit_frequency",
        sizes=(40, 200),
        alpha=0.85,
        palette="Set2",
        ax=ax,
    )
    ax.scatter(
        centers_df["annual_income_k"],
        centers_df["spending_score"],
        s=220,
        c="black",
        marker="X",
        label="Centroids",
        zorder=5,
    )
    ax.set_title("Customer Segments: Annual Income vs. Spending Score")
    ax.set_xlabel("Annual Income ($k)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_segment_profiles(df_segmented: pd.DataFrame, output_path: Path) -> None:
    """Plot mean feature values across each customer segment."""
    melted = df_segmented.melt(
        id_vars="segment",
        value_vars=FEATURE_COLUMNS,
        var_name="metric",
        value_name="value",
    )
    fig, ax = plt.subplots(figsize=(9.5, 5))
    sns.barplot(data=melted, x="metric", y="value", hue="segment", palette="Set2", errorbar=None, ax=ax)
    ax.set_title("Average Behavior Profile by Customer Segment")
    ax.set_xlabel("Customer Metric")
    ax.set_ylabel("Average Value")
    ax.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_visualizations(
    df_segmented: pd.DataFrame,
    centers_df: pd.DataFrame,
    elbow_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    """Generate and save all clustering evaluation and segment plots."""
    sns.set_theme(style="whitegrid")
    output_dir.mkdir(parents=True, exist_ok=True)

    elbow_path = output_dir / "elbow_curve.png"
    scatter_path = output_dir / "customer_segments.png"
    profiles_path = output_dir / "segment_profiles.png"

    _save_elbow_plot(elbow_df, elbow_path)
    _save_segments_scatter(df_segmented, centers_df, scatter_path)
    _save_segment_profiles(df_segmented, profiles_path)

    return {
        "elbow_curve": elbow_path,
        "customer_segments": scatter_path,
        "segment_profiles": profiles_path,
    }


def train_and_segment(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    n_clusters: int = 4,
    random_state: int = 42,
) -> SegmentationResult:
    """Scale features, fit K-Means, label segments, save artifacts, and generate plots."""
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2.")

    df = load_customer_data(dataset_path)
    X = df[FEATURE_COLUMNS].astype(float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    elbow_df = compute_elbow_metrics(X_scaled, k_min=2, k_max=min(8, len(df) - 1), random_state=random_state)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_ids = kmeans.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, cluster_ids))

    unscaled_centers = scaler.inverse_transform(kmeans.cluster_centers_)
    centers_df = pd.DataFrame(unscaled_centers, columns=FEATURE_COLUMNS)
    segment_map = assign_segment_labels(centers_df)

    df_segmented = df.copy()
    df_segmented["cluster_id"] = cluster_ids
    df_segmented["segment"] = df_segmented["cluster_id"].map(segment_map)

    summary_flat = pd.DataFrame({
        "customers": df_segmented.groupby("segment")["cluster_id"].count(),
        "avg_income_k": df_segmented.groupby("segment")["annual_income_k"].mean().round(1),
        "avg_spending_score": df_segmented.groupby("segment")["spending_score"].mean().round(1),
        "avg_visit_frequency": df_segmented.groupby("segment")["visit_frequency"].mean().round(1),
    }).sort_values("avg_spending_score", ascending=False)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    segmented_csv_path = out_dir / "segmented_customers.csv"
    df_segmented.to_csv(segmented_csv_path, index=False)

    plot_paths = generate_visualizations(df_segmented, centers_df, elbow_df, out_dir)

    model_out = Path(model_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": kmeans,
        "scaler": scaler,
        "feature_names": FEATURE_COLUMNS,
        "segment_map": segment_map,
        "recommendations": SEGMENT_RECOMMENDATIONS,
    }
    with model_out.open("wb") as fh:
        pickle.dump(artifact, fh)

    return SegmentationResult(
        model_path=model_out,
        segmented_csv_path=segmented_csv_path,
        plot_paths=plot_paths,
        n_customers=len(df_segmented),
        n_clusters=n_clusters,
        silhouette=round(sil, 4),
        inertia=round(float(kmeans.inertia_), 2),
        segment_summary=summary_flat,
        elbow_metrics=elbow_df,
    )


def load_segmentation_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict:
    """Load the saved K-Means segmentation artifact from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run 'python run_segmentation.py' first."
        )
    with path.open("rb") as fh:
        return pickle.load(fh)


def predict_customer_segment(
    annual_income_k: float,
    spending_score: float,
    visit_frequency: float,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> CustomerSegmentPrediction:
    """Predict which customer segment a new customer belongs to."""
    if annual_income_k < 0 or visit_frequency < 0:
        raise ValueError("annual_income_k and visit_frequency must be non-negative.")
    if not 1 <= spending_score <= 100:
        raise ValueError("spending_score must be between 1 and 100.")

    artifact = load_segmentation_model(model_path)
    scaler: StandardScaler = artifact["scaler"]
    kmeans: KMeans = artifact["model"]
    feature_names: list[str] = artifact["feature_names"]
    segment_map: dict[int, str] = artifact["segment_map"]
    recommendations: dict[str, str] = artifact["recommendations"]

    row = pd.DataFrame(
        [[float(annual_income_k), float(spending_score), float(visit_frequency)]],
        columns=feature_names,
    )
    scaled_row = scaler.transform(row)
    cluster_id = int(kmeans.predict(scaled_row)[0])
    segment = segment_map.get(cluster_id, f"Segment {cluster_id + 1}")
    recommendation = recommendations.get(
        segment, "Send tailored offers aligned with purchase history."
    )

    return CustomerSegmentPrediction(
        cluster_id=cluster_id,
        segment=segment,
        recommendation=recommendation,
        features={
            "annual_income_k": float(annual_income_k),
            "spending_score": float(spending_score),
            "visit_frequency": float(visit_frequency),
        },
    )
