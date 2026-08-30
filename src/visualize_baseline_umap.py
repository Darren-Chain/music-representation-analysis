from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import umap

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "metadata_with_baseline.csv"
OUTPUT_PATH = ROOT / "results" / "baseline_umap.png"

GROUP_LABELS = {
    "mainstream_hit": "Mainstream hits",
    "city_pop": "Classic City Pop",
    "indie_lower": "Low-view indie",
}


def popularity_bucket(views):
    v = float(views)
    if v >= 1000:
        return ">= 1B views"
    if v >= 100:
        return ">= 100M views"
    return "< 100M views"


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH).dropna(subset=["bpm"]).copy()
    feature_cols = [
        "bpm", "rms_energy", "spectral_centroid", "spectral_contrast",
        "zero_crossing_rate", *[f"mfcc_{i}" for i in range(1, 14)]
    ]

    X = StandardScaler().fit_transform(df[feature_cols].to_numpy())
    coords = umap.UMAP(n_neighbors=5, min_dist=0.3, random_state=42).fit_transform(X)
    df["umap_1"], df["umap_2"] = coords[:, 0], coords[:, 1]
    df["group_label"] = df["group"].map(GROUP_LABELS).fillna(df["group"])
    df["popularity"] = df["views_mil"].apply(popularity_bucket)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=220)
    for label, group in df.groupby("group_label"):
        axes[0].scatter(group["umap_1"], group["umap_2"], label=label, s=55)
    axes[0].set_title("Traditional audio features — by group")
    axes[0].set_xlabel("UMAP Dimension 1")
    axes[0].set_ylabel("UMAP Dimension 2")
    axes[0].legend()

    for label, group in df.groupby("popularity"):
        axes[1].scatter(group["umap_1"], group["umap_2"], label=label, s=55)
    axes[1].set_title("Traditional audio features — by popularity")
    axes[1].set_xlabel("UMAP Dimension 1")
    axes[1].set_ylabel("UMAP Dimension 2")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
