import numpy as np

from src.build_dataset import face_labels_from_edges
from src.descriptors.alignment import align_mesh
from src.utility import read_eseg, read_mesh, rng_rotation, rotate_y

from .camera import Camera
from .rasterize import Rasterizer


def render(path, cfg):
    rasterizer = Rasterizer(cfg["size"])

    V, F = read_mesh(path)
    V = align_mesh(V, F)
    angle = rng_rotation(path).uniform(0, 2 * np.pi)
    V = V @ rotate_y(angle).T

    views = []
    for elev in cfg["elevations"]:
        for azim in cfg["azimuths"]:
            camera = Camera({**cfg, "elev": elev, "azim": azim})
            cam, uv = camera.project(V)
            views.append(rasterizer.rasterize(cam, uv, F, camera.focal))
    shaded, depth, face_id = (np.stack(x) for x in zip(*views))

    return {"shaded": shaded.astype(np.float16),
            "depth": depth.astype(np.float16),
            "face_id": face_id.astype(np.int32),
            "face_labels": face_labels_from_edges(F, read_eseg(path)),
            "angle": angle}
