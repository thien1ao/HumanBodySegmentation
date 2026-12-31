import numpy as np


class Camera:
    def __init__(self, cfg):
        self.elev = cfg["elev"]
        self.azim = cfg["azim"]
        self.dist = cfg["dist"]
        self.fov = cfg["fov"]
        self.size = cfg["size"]

    @property
    def position(self):
        e = np.radians(self.elev)
        a = np.radians(self.azim)
        
        x = self.dist * np.cos(e) * np.sin(a)
        y = self.dist * np.sin(e)
        z = self.dist * np.cos(e) * np.cos(a)

        return np.array([x, y, z])

    @property
    def w2c(self):
        forward = -self.position / np.linalg.norm(self.position)
        right = np.cross(forward, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        return np.stack([right, down, forward])

    @property
    def c2w(self):
        return self.w2c.T

    @property
    def focal(self):
        return 0.5 * self.size / np.tan(np.radians(self.fov) / 2)

    def project(self, V):
        cam = (V - self.position) @ self.c2w
        uv = self.focal * cam[:, :2] / cam[:, 2:] + self.size / 2
        return cam, uv