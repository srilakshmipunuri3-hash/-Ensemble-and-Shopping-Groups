"""Generate 30 synthetic two-feature shopping observations and compare clustering methods."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
REPORTS = ROOT / "reports"
OUT.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

def make_data():
    rng = np.random.default_rng(RANDOM_STATE)
    # Synthetic values: visits per month and spending units; generated only for this exercise.
    group_a = rng.normal(loc=[3, 25], scale=[0.8, 6], size=(10, 2))
    group_b = rng.normal(loc=[8, 75], scale=[1.0, 9], size=(10, 2))
    group_c = rng.normal(loc=[14, 45], scale=[1.2, 7], size=(10, 2))
    return np.vstack([group_a, group_b, group_c])

def main():
    X = make_data()
    df = pd.DataFrame(X, columns=["visits_per_month", "spending_units"])
    df.insert(0, "sample_id", np.arange(1, 31))
    df.to_csv(OUT / "shopping_sample.csv", index=False)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Explicit parameters for reproducibility.
    models = {
        "K-Means": KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE),
        "Hierarchical": AgglomerativeClustering(n_clusters=3, linkage="ward"),
        "DBSCAN": DBSCAN(eps=0.55, min_samples=3),
    }
    labels = {}
    for name, model in models.items():
        labels[name] = model.fit_predict(X_scaled)

    # Plot original two-feature space, with algorithm-assigned labels.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (name, lab) in zip(axes, labels.items()):
        scatter = ax.scatter(X[:, 0], X[:, 1], c=lab, cmap="tab10", s=55, edgecolor="black", linewidth=0.3)
        ax.set_title(name)
        ax.set_xlabel("Visits per month")
        ax.set_ylabel("Spending units")
    fig.suptitle("Synthetic shopping observations: clustering comparison")
    plt.tight_layout()
    plt.savefig(OUT / "clustering_comparison.png", dpi=160)
    plt.close()

    # PCA representation experiment (two input features -> two principal components).
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels["K-Means"], cmap="tab10", s=60, edgecolor="black", linewidth=0.3)
    ax.set_title("PCA representation of scaled data (colour = K-Means label)")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    plt.tight_layout()
    plt.savefig(OUT / "pca_clusters.png", dpi=160)
    plt.close()

    summary = []
    for name, lab in labels.items():
        unique, counts = np.unique(lab, return_counts=True)
        groups = ", ".join(f"{int(k)}:{int(v)}" for k, v in zip(unique, counts))
        noise = int(np.sum(lab == -1)) if name == "DBSCAN" else 0
        summary.append(f"{name}: labels/counts = {groups}; noise points = {noise}.")
    explained = pca.explained_variance_ratio_
    lines = [
        "CLUSTERING OBSERVATIONS REPORT",
        "Data: 30 synthetic observations with two features (visits per month, spending units).",
        "Seed: 42. Features were standardized using StandardScaler before clustering.",
        "Parameters: K-Means(n_clusters=3, n_init=10); Hierarchical(Agglomerative, n_clusters=3, Ward linkage);",
        "DBSCAN(eps=0.55, min_samples=3).",
        "",
        *summary,
        "",
        f"PCA explained variance ratios: PC1={explained[0]:.4f}, PC2={explained[1]:.4f}.",
        f"Total variance represented by two components: {explained.sum():.4f}.",
        "Observation: K-Means and hierarchical clustering are configured to return three groups, while DBSCAN determines groups from density and may label some observations as noise (-1).",
        "Important: these are algorithm-generated groups in synthetic data, not proven or validated customer categories."
    ]
    (REPORTS / "clustering_observations.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
