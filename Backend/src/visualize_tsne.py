import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


def plot_tsne(features, labels, class_names, save_path=None):
    """Visualize model features in two dimensions."""
    features = np.asarray(features)
    labels = np.asarray(labels).reshape(-1)

    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError("Features and labels have incompatible shapes.")

    if len(features) < 4:
        raise ValueError("At least 4 samples are required.")

    tsne = TSNE(
        n_components=2,
        perplexity=min(30, len(features) - 1),
        random_state=42,
        init="pca",
        learning_rate="auto"
    )

    points = tsne.fit_transform(features)

    plt.figure(figsize=(8, 6))

    for i, name in enumerate(class_names):
        mask = labels == i
        plt.scatter(
            points[mask, 0],
            points[mask, 1],
            label=name,
            s=15,
            alpha=0.7
        )

    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.title("t-SNE Feature Visualization")
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)

    plt.show()
    return points


if __name__ == "__main__":
    # Synthetic features for testing only
    rng = np.random.default_rng(42)

    classes = ["CNV", "DME", "DRUSEN", "NORMAL"]
    labels = np.repeat(np.arange(4), 50)

    features = np.vstack([
        rng.normal(loc=i * 3, scale=1, size=(50, 16))
        for i in range(4)
    ])

    points = plot_tsne(features, labels, classes)

    print("Input features:", features.shape)
    print("t-SNE output:", points.shape)
    print("t-SNE test completed successfully!")
