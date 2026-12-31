import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_preview(data, path):
    """Rows: shaded, depth, labels. Columns: views."""
    n_views = len(data["shaded"])
    fig, axes = plt.subplots(3, n_views, figsize=(2 * n_views, 6))

    for i in range(n_views):
        visible = data["face_id"][i] >= 0
        depth = np.where(visible, data["depth"][i], np.nan)
        labels = np.ma.masked_where(~visible, data["face_labels"][data["face_id"][i]])

        axes[0, i].imshow(data["shaded"][i].astype(np.float32), cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(depth, cmap="viridis")
        axes[2, i].imshow(labels, cmap="tab10", vmin=0, vmax=9, interpolation="nearest")

    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
