from collections import defaultdict
from itertools import combinations

import numpy as np

from .basic_features import get_normals_and_areas


def build_face_adjacency(F):
    edge_to_faces = defaultdict(list)
    for face_idx, (a, b, c) in enumerate(np.asarray(F, dtype=np.int64)):
        for edge in ((a, b), (b, c), (c, a)):
            edge_key = (edge[0], edge[1]) if edge[0] < edge[1] else (edge[1], edge[0])
            edge_to_faces[edge_key].append(face_idx)

    pairs = []
    for faces in edge_to_faces.values():
        for i, j in combinations(faces, 2):
            pairs.append((i, j))
            pairs.append((j, i))

    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def angles_between_vectors(u, w, eps=1e-12):
    norms = np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1)
    cos = np.divide(np.sum(u * w, axis=-1), norms, out=np.zeros_like(norms), where=norms > eps)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def triangle_inner_angles(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]

    theta1 = angles_between_vectors(b - a, c - a)
    theta2 = angles_between_vectors(c - b, a - b)
    theta3 = angles_between_vectors(a - c, b - c)
    return np.stack([theta1, theta2, theta3], axis=1)


def cotangent(angles, eps=1e-12):
    sin = np.sin(angles)
    return np.divide(np.cos(angles), sin, out=np.zeros_like(sin), where=np.abs(sin) > eps)


def compute_vertex_stats(V, F):
    _, face_areas = get_normals_and_areas(V, F)
    corners = F.ravel()
    areas = np.bincount(corners, np.repeat(face_areas / 3.0, 3), minlength=len(V))
    angle_sums = np.bincount(corners, triangle_inner_angles(V, F).ravel(), minlength=len(V))
    return areas, angle_sums


def face_convexity_stats(centers, normals, F, eps=1e-12):
    src, dst = build_face_adjacency(F).T
    values = np.sum((centers[dst] - centers[src]) * (normals[dst] - normals[src]), axis=1)
    signs = np.where(np.abs(values) > eps, np.sign(values), 0.0)

    counts = np.maximum(np.bincount(src, minlength=len(F)), 1)
    mean_sign = np.bincount(src, signs, minlength=len(F)) / counts
    convex_frac = np.bincount(src, signs > 0, minlength=len(F)) / counts
    return mean_sign, convex_frac


def boundary_vertices(V, F):
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]))
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    
    mask = np.zeros(len(V), dtype=bool)
    mask[edges[counts == 1]] = True
    return mask


def gaussian_curvature(V, F, eps=1e-12):
    areas, angle_sums = compute_vertex_stats(V, F)
    full_angle = np.where(boundary_vertices(V, F), np.pi, 2.0 * np.pi)
    vertex_k = np.divide(full_angle - angle_sums, areas, out=np.zeros(len(V)), where=areas > eps)
    return vertex_k[F].mean(axis=1)


def mean_curvature(V, F, eps=1e-12):
    areas, _ = compute_vertex_stats(V, F)
    cots = cotangent(triangle_inner_angles(V, F), eps)

    laplacian = np.zeros((len(V), 3))
    for k in range(3):
        i, j = F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        flux = 0.5 * cots[:, k, None] * (V[j] - V[i])
        np.add.at(laplacian, i, flux)
        np.add.at(laplacian, j, -flux)

    h_vec = np.divide(laplacian, areas[:, None], out=np.zeros_like(laplacian), where=areas[:, None] > eps)
    return 0.5 * np.linalg.norm(h_vec, axis=1)[F].mean(axis=1)