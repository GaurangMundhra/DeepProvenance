"""
utils/tsne_plot.py
t-SNE visualization of the fingerprint encoder embedding space.
Used by Module 3 to show where a query image falls relative to known generators.
"""

import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

# Generator color palette (cyberpunk theme)
GENERATOR_COLORS = {
    "StyleGAN2":        "#00f5ff",   # cyan
    "StableDiffusion":  "#ff2d55",   # red
    "DALL-E":           "#ffd60a",   # yellow
    "REAL":             "#32d74b",   # green
    "Unknown":          "#8e8e93",   # gray
}


def compute_tsne(
    embeddings: np.ndarray,
    perplexity: int = 30,
    n_iter: int = 1000,
    random_state: int = config.SEED,
) -> np.ndarray:
    """
    Compute 2D t-SNE projection of embedding array.

    Args:
        embeddings    — (N, D) float array
        perplexity    — t-SNE perplexity (usually 5–50)
        n_iter        — number of optimization iterations
        random_state  — reproducibility seed

    Returns:
        (N, 2) float array of 2D coordinates
    """
    from sklearn.manifold import TSNE

    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, max(5, len(embeddings) - 1)),
        n_iter=n_iter,
        random_state=random_state,
        init="pca",
        learning_rate="auto",
    )
    return tsne.fit_transform(embeddings)


def plot_tsne(
    embeddings: np.ndarray,
    labels: list,
    query_embedding: np.ndarray = None,
    save_path: str = None,
    title: str = "Generator Fingerprint Embedding Space (t-SNE)",
) -> str:
    """
    Plot the t-SNE embedding space colored by generator type.
    Optionally highlights a query point.

    Args:
        embeddings       — (N, D) reference embeddings
        labels           — list of N generator label strings
        query_embedding  — (D,) query point to highlight (optional)
        save_path        — save PNG to disk if given
        title            — plot title

    Returns:
        base64-encoded PNG string
    """
    # Add query to embedding matrix for projection
    all_embeds = embeddings
    if query_embedding is not None:
        all_embeds = np.vstack([embeddings, query_embedding.reshape(1, -1)])

    coords = compute_tsne(all_embeds)

    ref_coords = coords[:len(embeddings)]
    query_coord = coords[len(embeddings):] if query_embedding is not None else None

    unique_labels = sorted(set(labels))

    fig, ax = plt.subplots(figsize=(10, 8), facecolor="#0d0d1a")
    ax.set_facecolor("#0d0d1a")
    ax.tick_params(colors="#8e8e93")
    ax.spines[:].set_color("#2c2c3e")

    # Plot reference points
    for label in unique_labels:
        mask = np.array(labels) == label
        color = GENERATOR_COLORS.get(label, "#8e8e93")
        ax.scatter(
            ref_coords[mask, 0],
            ref_coords[mask, 1],
            c=color,
            label=label,
            alpha=0.6,
            s=20,
            edgecolors="none",
        )

    # Highlight query point
    if query_coord is not None:
        ax.scatter(
            query_coord[0, 0],
            query_coord[0, 1],
            c="#ffffff",
            s=300,
            marker="*",
            zorder=10,
            edgecolors="#00f5ff",
            linewidths=2,
            label="Query Image",
        )
        # Draw a ring
        ax.scatter(
            query_coord[0, 0],
            query_coord[0, 1],
            c="none",
            s=600,
            marker="o",
            edgecolors="#00f5ff",
            linewidths=1.5,
            zorder=9,
            alpha=0.7,
        )

    legend = ax.legend(
        frameon=True,
        framealpha=0.3,
        facecolor="#1a1a2e",
        edgecolor="#2c2c3e",
        labelcolor="#e0e0e0",
        fontsize=10,
    )

    ax.set_title(title, color="#00f5ff", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("t-SNE Dimension 1", color="#8e8e93", fontsize=10)
    ax.set_ylabel("t-SNE Dimension 2", color="#8e8e93", fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0d0d1a")

    buf = io.BytesIO()
    plt.savefig(buf, format="PNG", dpi=120, bbox_inches="tight", facecolor="#0d0d1a")
    plt.close()
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def compute_tsne_position(
    query_embedding: np.ndarray,
    reference_embeddings: np.ndarray = None,
    reference_labels: list = None,
) -> dict:
    """
    Compute t-SNE position of a query embedding relative to references.
    If no reference provided, returns a dummy position.

    Returns:
        dict with keys:
            tsne_plot_b64  — base64 PNG of the t-SNE plot
            nearest_label  — label of the nearest reference point
            nearest_dist   — cosine distance to nearest neighbor
    """
    if reference_embeddings is None or len(reference_embeddings) < 5:
        # Generate synthetic reference for visualization
        n_per_class = 15
        synthetic_embeds = []
        synthetic_labels = []
        for i, gen in enumerate(config.GENERATOR_CLASSES):
            center = np.random.randn(query_embedding.shape[0]) * 0.5
            center[i * 5:(i + 1) * 5] += 2.0
            pts = center + np.random.randn(n_per_class, query_embedding.shape[0]) * 0.3
            synthetic_embeds.append(pts)
            synthetic_labels.extend([gen] * n_per_class)
        reference_embeddings = np.vstack(synthetic_embeds)
        reference_labels = synthetic_labels

    tsne_b64 = plot_tsne(
        embeddings=reference_embeddings,
        labels=reference_labels,
        query_embedding=query_embedding,
    )

    # Cosine similarity to find nearest
    norms = np.linalg.norm(reference_embeddings, axis=1, keepdims=True) + 1e-8
    normed_refs = reference_embeddings / norms
    normed_query = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
    sims = normed_refs @ normed_query
    nearest_idx = int(sims.argmax())
    nearest_label = reference_labels[nearest_idx]
    nearest_dist = float(1.0 - sims[nearest_idx])

    return {
        "tsne_plot_b64": tsne_b64,
        "nearest_label": nearest_label,
        "nearest_dist":  nearest_dist,
    }


if __name__ == "__main__":
    # Synthetic demo
    np.random.seed(42)
    n = 200
    embeds = np.random.randn(n, 128).astype(np.float32)
    labels = np.random.choice(config.GENERATOR_CLASSES, size=n).tolist()
    query  = np.random.randn(128).astype(np.float32)

    b64 = plot_tsne(embeds, labels, query_embedding=query, title="Test t-SNE")
    print(f"[t-SNE] base64 length: {len(b64)} chars")
    print("[t-SNE] Plot generated successfully")
