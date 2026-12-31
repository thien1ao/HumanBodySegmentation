from pathlib import Path

import numpy as np
import pandas as pd

from src.utility import ROOT, list_meshes, read_eseg, read_mesh, save
from src.descriptors.build_feature_matrix import build_feature_matrix
from src.descriptors.alignment import align_mesh
from src.descriptors.heat_kernel import get_eigenpairs, heuristic_energies, heuristic_time


def face_labels_from_edges(F, edge_labels):
    edge_ids, face_edges = {}, []

    for a, b, c in F:
        face_edges.append([
            edge_ids.setdefault(tuple(sorted(e)), len(edge_ids))
            for e in ((a, b), (b, c), (c, a))
        ])

    assert len(edge_ids) == len(edge_labels)
    a, b, c = np.asarray(edge_labels)[np.array(face_edges)].T
    return (np.where(b == c, b, a) - 1).astype(np.int64)


def load_mesh(path, k=128):
    V, F = read_mesh(path)
    V = align_mesh(V, F)
    evals, evecs = get_eigenpairs(V, F, k)
    return {"path": path, "V": V, "F": F, "evals": evals, "evecs": evecs}


def build_dataset(meshes, t, energies, sigma, eps=1e-12):
    frames = []

    for m in meshes:
        V, F, path = m["V"], m["F"], m["path"]
        df = build_feature_matrix(V, F, m["evals"], m["evecs"], t, energies, sigma, eps)
        df.insert(0, "name", Path(path).stem)
        df.insert(1, "face_id", np.arange(len(F)))
        df["y"] = face_labels_from_edges(F, read_eseg(path))
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def build_train_test(k=128):
    train_paths, test_paths = list_meshes(ROOT)
    train_meshes = [load_mesh(p, k) for p in train_paths]
    test_meshes = [load_mesh(p, k) for p in test_paths]

    train_evals = [m["evals"] for m in train_meshes]
    t = heuristic_time(train_evals)
    energies, sigma = heuristic_energies(train_evals)

    return build_dataset(train_meshes, t, energies, sigma), build_dataset(test_meshes, t, energies, sigma)