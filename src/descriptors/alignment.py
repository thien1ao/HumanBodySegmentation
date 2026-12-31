import numpy as np

from .basic_features import get_centers, get_normals_and_areas


def align_mesh(V, F, eps=1e-12):
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    
    _, areas = get_normals_and_areas(V, F)
    total_area = areas.sum()
    
    centers = get_centers(V, F)    
    centroid = np.average(centers, axis=0, weights=areas)
    V = V - centroid
    V = V / np.sqrt(total_area)

    covariance = np.cov(V, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(covariance)

    order = np.argsort(eigvals)[::-1]
    h, w, d = eigvecs[:, order].T

    R = np.column_stack([w, h, d])

    # determine the sign of prinicipal vertical axis
    height = centers @ R[:, 1]
    height -= np.average(height, weights=areas)

    if np.average(height**3, weights=areas) > 0:
        R[:, 1] *= -1.0
        
    # ensure right-handed coorfdinate system
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1.0

    return V @ R