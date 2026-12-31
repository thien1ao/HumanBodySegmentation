import numpy as np


class Rasterizer:
    def __init__(self, size=256):
        self.size = size

    @staticmethod
    def face_normals(cam, F):
        tri =cam[F]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]

        normals = np.cross(b - a, c - a)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        return normals

    def bbox(self, tri):
        lo = np.ceil(tri.min(axis=0) - 0.5)
        hi = np.floor(tri.max(axis=0) - 0.5)
        
        lo = np.clip(lo, 0, self.size).astype(int)
        hi = np.clip(hi, -1, self.size - 1).astype(int)
        
        return lo, hi

    def barycentric(self, x, y, tri, eps=1e-12):
        a, b, c = tri
        area =  (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        if abs(area) < eps:
            return None
        
        alpha = ((c[0] - b[0]) * (y - b[1]) - (c[1] - b[1]) * (x - b[0])) / area
        beta = ((a[0] - c[0]) * (y - c[1])- (a[1] - c[1]) * (x - c[0])) / area
        gamma = 1.0 - alpha - beta
        return np.stack([alpha, beta, gamma])

    def rasterize(self, cam, uv, F, focal, eps=1e-9):
        size = self.size
        z = cam[:, 2]
        normals = self.face_normals(cam, F)

        zbuf = np.full((size, size), np.inf, dtype=cam.dtype)
        face_id = np.full((size, size), -1, dtype=np.int64)
        shaded = np.zeros((size, size), dtype=cam.dtype)

        for i, idx in enumerate(F):
            tri = uv[idx]
            pz = z[idx]

            lo, hi = self.bbox(tri)
            (u0, v0), (u1, v1) = lo, hi

            if u1 < u0 or v1 < v0:
                continue

            u, v = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
            x, y = u + 0.5, v + 0.5

            weights = self.barycentric(x, y, tri)
            if weights is None:
                continue
            alpha, beta, gamma = weights
            
            mask = (alpha >= -eps) & (beta >= -eps) & (gamma >= -eps)
            depth = 1.0 / (alpha / pz[0] + beta / pz[1] + gamma / pz[2])

            mask = mask & (depth < zbuf[v, u])
            
            if not np.any(mask):
                continue

            px, py = v[mask], u[mask]
            zbuf[px, py] = depth[mask]
            face_id[px, py] = i
            
            r_x = (x[mask] - size / 2) / focal
            r_y = (y[mask] - size / 2) / focal
            r_z = np.ones(np.count_nonzero(mask))

            rays = np.stack([r_x, r_y, r_z], axis=1)
            rays /= np.linalg.norm(rays, axis=1 , keepdims=True)

            shaded[px, py] = np.abs(rays @ normals[i])
        
        zbuf[face_id < 0] = 0
        return shaded, zbuf, face_id