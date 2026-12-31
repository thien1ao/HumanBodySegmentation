import numpy as np
import pandas as pd

from .curvature import (
    face_convexity_stats,
    gaussian_curvature,
    mean_curvature,
)

from .basic_features import (
    get_centers,
    get_normals_and_areas,
    get_edge_lengths,
    get_aspect_ratio,
    get_perimeter,
)

from .heat_kernel import (
    mass_matrix,
    compute_hks,
    compute_hms,
    compute_wks
)


def build_feature_matrix(V, F, evals, evecs, t, energies, sigma, eps=1e-12):
    """ extract geometric, curvature and spectral features.
    
    Features are computed per triangle, vertex-based curvature and spectral descriptors
    aggregated over vertices.
    
    Params:
        V: --
        F: --
        t: time heuristics for HKS and HMS
        enegies: energy heuristics for WKS
        sigma: WKS spectral bandwith
        eps: numerical stability
    """
    centers = get_centers(V, F)
    normals, areas = get_normals_and_areas(V, F)

    edge_lengths = get_edge_lengths(V, F)
    perimeter = get_perimeter(edge_lengths)
    aspect = get_aspect_ratio(edge_lengths)

    mean_sign, convex_frac = face_convexity_stats(centers, normals, F)
    k_gauss = gaussian_curvature(V, F, eps)
    h_mean = mean_curvature(V, F, eps)

    data = {
        "center_x": centers[:, 0],
        "center_y": centers[:, 1],
        "center_z": centers[:, 2],
        "normal_x": normals[:, 0],
        "normal_y": normals[:, 1],
        "normal_z": normals[:, 2],
        "area": areas,
        "perimeter": perimeter,
        "aspect_ratio": aspect,
        "mean_sign": mean_sign,
        "convex_frac": convex_frac,
        "gaussian_curvature": k_gauss,
        "mean_curvature": h_mean,
    }

    area = mass_matrix(V, F).diagonal().sum()

    heat = {
        "hks": np.log(compute_hks(evals, evecs, area, t) + 1e-12),
        "hms": compute_hms(evals, evecs, area, t),
        "wks": compute_wks(evals, evecs, energies, sigma)
    }

    for name, vals in heat.items():
        face_vals = vals[F].mean(axis=1)

        for i in range(face_vals.shape[1]):
            data[f"{name}_{i}"] = face_vals[:, i]

    return pd.DataFrame(data)
