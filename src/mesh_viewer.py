import mpl_toolkits.mplot3d as a3
import matplotlib.colors as colors
import pylab as pl
import numpy as np


def init_plot():
    ax = pl.figure().add_subplot(111, projection='3d')
    # hide axis, thank to
    # https://stackoverflow.com/questions/29041326/3d-plot-with-matplotlib-hide-axes-but-keep-axis-labels/
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    # Get rid of the spines
    ax.xaxis.line.set_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.line.set_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.line.set_color((1.0, 1.0, 1.0, 0.0))
    # Get rid of the ticks
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    return (ax, [np.inf, -np.inf, np.inf, -np.inf, np.inf, -np.inf])


def depth_buffer_shaded_preview(data, path):
    n_views = len(data["shaded"])
    fig, axes = plt.subplots(3, n_views, figsize=(2 * n_views, 6), squeeze=False)

    for i in range(n_views):
        face_id = data["face_id"][i]
        visible = face_id >= 0
       
        depth = np.where(visible, data["depth"][i], np.nan)
        labels = np.ma.masked_where(~visible, data["face_labels"][np.maximum(face_id, 0)])

        axes[0, i].imshow(data["shaded"][i].astype(np.float32), cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(depth, cmap="viridis")
        axes[2, i].imshow(labels, cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
        
    for ax in axes.ravel():
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)