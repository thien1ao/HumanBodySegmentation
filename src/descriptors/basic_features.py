import numpy as np


def get_centers(V, F):
    return V[F].mean(axis=1)


def get_perimeter(edge_lengths):
    return np.sum(edge_lengths, axis=1)


def get_normals_and_areas(V, F):
    tri = V[F]
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    cross = np.cross(e1, e2)
    
    double_area = np.linalg.norm(cross, axis=1)
    area = 0.5 * double_area

    normals = np.divide(cross, double_area[:,None], out=np.zeros_like(cross), where=double_area[:, None] > 1e-12)
    return normals, area


def get_edge_lengths(V, F):
    tri = V[F]
    l01 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    l12 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    l02 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)
    
    return np.stack([l01, l12, l02], axis=1)


def get_aspect_ratio(edge_lengths, eps=1e-12):
    edge_lengths = np.asarray(edge_lengths)
    
    min_edge = edge_lengths.min(axis=1)
    max_edge = edge_lengths.max(axis=1)

    ratio = np.divide(max_edge, min_edge, out=np.zeros_like(max_edge, dtype=np.float64), where=min_edge > eps)
    return ratio


def get_relative_areas(area, eps=1e-12):
    area = np.asarray(area, dtype=np.float64)
    total = np.sum(area)

    if total <= eps:
        return np.zeros_like(area)

    return area / total