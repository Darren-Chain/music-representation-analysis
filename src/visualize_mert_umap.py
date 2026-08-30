from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import umap

ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "data" / "metadata.csv"
EMBEDDING_PATH = ROOT / "outputs" / "mert_embeddings.npz"
OUTPUT_PATH = ROOT / "results" / "mert_umap.png"

GROUP_LABELS = {
    "mainstream_hit": "Mainstream hits",
    "city_pop": "Classic City Pop",
    "indie_lower": "Low-view indie",
}


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_csv(METADATA_PATH)
    npz = np.load(EMBEDDING_PATH)

    vectors, rows = [], []
    for _, row in df.iterrows():
        filename = row["filename"]
        if filename not in npz:
            print(f"Embedding missing: {filename}")
            continue
        vectors.append(npz[filename])
        rows.append(row)

    plot_df = pd.DataFrame(rows).reset_index(drop=True)
    X = np.asarray(vectors)
    X = StandardScaler().fit_transform(X)
    coords = umap.UMAP(n_neighbors=5, min_dist=0.3, random_state=42).fit_transform(X)
    plot_df["umap_1"], plot_df["umap_2"] = coords[:, 0], coords[:, 1]
    plot_df["group_label"] = plot_df["group"].map(GROUP_LABELS).fillna(plot_df["group"])

    fig, ax = plt.subplots(figsize=(11, 9), dpi=220)
    for label, group in plot_df.groupby("group_label"):
        ax.scatter(group["umap_1"], group["umap_2"], label=label, s=70)

    for _, row in plot_df.iterrows():
        ax.annotate(
            f"{row['song']}\n({row['artist']})",
            (row["umap_1"], row["umap_2"]),
            xytext=(6, 4), textcoords="offset points", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.7", alpha=0.65),
        )

    ax.set_title("MERT representations projected with UMAP")
    # UMAP axes do not have direct musical semantics; only neighborhood structure is interpreted.
    ax.set_xlabel("UMAP Dimension 1")
    ax.set_ylabel("UMAP Dimension 2")
    ax.legend(title="Group")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
