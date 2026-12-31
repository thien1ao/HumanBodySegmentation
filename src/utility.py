import glob
import os
from pathlib import Path
import zlib

import numpy as np
import torch
import open3d as o3d

ROOT = Path(__file__).resolve().parent.parent / "human_seg"


def get_basename(path):
    return os.path.basename(path).split("__")[0]


def read_eseg(path):
    return np.loadtxt(ROOT / "seg" / f"{Path(path).stem}.eseg", dtype=int)

    
def list_meshes(path):
    train_paths = sorted(glob.glob(f"{path}/train/*.obj"))
    test_paths = sorted(glob.glob(f"{path}/test/*.obj"))
    return train_paths, test_paths


def read_mesh(path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    V = np.asarray(mesh.vertices)
    F = np.asanyarray(mesh.triangles)
    return V, F


def create_mesh_o3d(path):
    V, F = read_mesh(path)
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(V)
    mesh.triangles = o3d.utility.Vector3dVector(F)
    return mesh


def save(train, test):
    out_dir = ROOT.parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    
    train.to_parquet(out_dir / "train.parquet", index=False)
    test.to_parquet(out_dir / "test.parquet", index=False)
    print(f"train: {train.shape} | test: {test.shape}")


def rng_rotation(path):
    return np.random.default_rng(zlib.crc32(Path(path).stem.encode()))


def rotate_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotate_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return None