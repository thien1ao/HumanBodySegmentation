import numpy as np
from scipy import sparse
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh

from .curvature import cotangent, triangle_inner_angles, get_normals_and_areas


def laplacian(V, F):
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    n_v = len(V)

    angles = triangle_inner_angles(V, F)
    cots = cotangent(angles)

    opp_edges = [
        (0, 1, 2),
        (1, 0, 2),
        (2, 0, 1)
    ]

    rows, cols, vals = [], [], []

    for opp_col, opp_left, opp_right in opp_edges:
        w = 0.5 * cots[:, opp_col]
        u = F[:, opp_left]
        v = F[:, opp_right]

        # Off-diagonal
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([-w, -w])

        # Diagonal
        rows.extend([u, v])
        cols.extend([u, v])
        vals.extend([w, w])

    row_idx = np.concatenate(rows)
    col_idx = np.concatenate(cols)
    data = np.concatenate(vals)

    L = coo_matrix((data, (row_idx, col_idx)), shape=(n_v, n_v))
    return L.tocsc()


def mass_matrix(V, F):
    _, areas = get_normals_and_areas(V, F)
    mass = np.bincount(F.ravel(), weights=np.repeat(areas / 3.0, 3), minlength=len(V))
    return diags(np.maximum(mass, 1e-12)).tocsc()


def get_eigenpairs(V, F, k=30):
    n_v = len(V)

    L = laplacian(V, F)
    M = mass_matrix(V, F)

    k = min(k + 1, n_v - 1)
    evals, evecs = eigsh(L, k, M, sigma=-1e-8, which="LM")

    order = np.argsort(evals)
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    return evals[1:], evecs[:, 1:]


def heuristic_time(evals, n_times=16, eps=1e-4):
    lam_min = np.median([ev[0] for ev in evals])
    lam_max = np.median([ev[-1] for ev in evals])

    c = -np.log(eps)
    t_min = c / lam_max
    t_max = c / lam_min
    return np.geomspace(t_min, t_max, n_times)


def compute_hks(evals, evecs, area, t, normalize=True):
    decay = np.exp(-evals[:, None] * t[None, :])
    hks = 1.0 / area + (evecs ** 2) @  decay

    if normalize:
        trace = 1.0 + decay.sum(axis=0)
        hks /= trace

    return hks


def compute_hms(evals, evecs, area, t):
    n_v = len(evecs)
    decay = np.exp(-evals[:, None] * t[None, :])
    self_heat = 1.0 / area  + (evecs ** 2) @ decay

    mode_sums = evecs.sum(axis=0)[:, None]
    row_sums = n_v / area + evecs @ (decay * mode_sums)
    return (row_sums - self_heat) / n_v


def heuristic_energies(evals, n_energies=16, width=7):
    lo = np.median([np.log(ev[0]) for ev in evals])
    hi = np.median([np.log(ev[-1]) for ev in evals])

    delta = (hi - lo) / (n_energies - 1 + 4 * width)
    sigma = width * delta

    energies = np.linspace(lo + 2 * sigma, hi - 2 * sigma, n_energies)
    return energies, sigma


def compute_wks(evals, evecs, energies, sigma):
    log_ev = np.log(np.maximum(evals, 1e-12))
    weights = np.exp(-(energies[None, :] - log_ev[:, None]) ** 2 / (2 * sigma ** 2))
    return (evecs ** 2) @ weights / weights.sum(axis=0)


#TODO  clean code plus comments
