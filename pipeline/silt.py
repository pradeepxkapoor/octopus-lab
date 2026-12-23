"""The soft part of the launch cloud in jetexit: fine silt that billows, drifts and hangs.

    python pipeline/silt.py sim <workdir>/jetexit [frame,frame,...]
    blender -b --factory-startup --python pipeline/silt.py -- vdb <workdir>/jetexit

"sim" moves the silt with numpy and writes one density grid per frame to
<workdir>/jetexit/silt/NNNN.npy. "vdb" runs inside Blender, which brings the
openvdb module, and turns those files into NNNN.vdb volumes for Cycles.
"""
import glob
import math
import os
import sys

import numpy as np

VOXEL = 12.0                                    # mm
ORIGIN = np.array([-1500.0, -760.0, -60.0])     # mm, low corner of the grid
DIM = (200, 127, 80)                            # voxels
PUFFS, GRAINS = 800, 90                         # puffs of silt, particles per puff
REFERENCE = 58                                  # this frame sets the overall density


def silt_folder(out):
    return os.path.join(out, 'silt')


def deposit(points, weight):
    """Spread weighted particles over the grid (trilinear)."""
    D = np.zeros(DIM, np.float32)
    q = (points - ORIGIN) / VOXEL - 0.5
    a = np.floor(q).astype(int)
    f = q - a
    ok = ((a >= 0) & (a < np.array(DIM) - 1)).all(1)
    a, f = a[ok], f[ok]
    w = weight[ok]
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ww = (w * (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                      * (f[:, 2] if dz else 1 - f[:, 2]))
                cell = np.ravel_multi_index((a[:, 0] + dx, a[:, 1] + dy, a[:, 2] + dz), DIM)
                D += np.bincount(cell, ww, int(np.prod(DIM))).reshape(DIM).astype(np.float32)
    return D


def blur(D, sigma):
    """Separable Gaussian blur, sigma in voxels."""
    R = int(math.ceil(2.6 * sigma))
    k = np.exp(-0.5 * (np.arange(-R, R + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in range(3):
        P = np.pad(D, [(R, R) if other == axis else (0, 0) for other in range(3)])
        D = sum(k[s] * np.take(P, np.arange(DIM[axis]) + s, axis) for s in range(2 * R + 1)).astype(np.float32)
    return D


class Cloud:
    """Silt particles in puffs. The order of the random calls decides the result, so keep it."""

    def __init__(self, ground, t0, seed):
        r = np.random.default_rng(seed)
        TAU = 2 * math.pi
        n = PUFFS * GRAINS

        def each(a):
            return np.repeat(a, GRAINS, 0)

        # puffs: where, when and how fast they leave the seabed
        wake = r.random(PUFFS) < 0.30
        ang = r.uniform(0, TAU, PUFFS)
        rad = 310 * np.sqrt(r.random(PUFFS))
        c = np.stack([rad * np.cos(ang) + 30, rad * np.sin(ang), np.zeros(PUFFS)], 1)
        c[wake, 0] = r.uniform(-520, 100, wake.sum())
        c[wake, 1] *= 0.42
        start = (t0 + 0.34 * r.random(PUFFS) ** 2
                 + np.where(wake, np.clip(-c[:, 0] / 900, 0, 0.6) + 0.10, 0) + rad / 1900)
        e = r.random(PUFFS)
        v = np.stack([np.cos(ang) * 460 * e + 200 * r.random(PUFFS), np.sin(ang) * 420 * e,
                      120 + 820 * r.random(PUFFS) ** 1.5], 1)
        v[wake] = np.stack([-r.uniform(200, 820, wake.sum()), r.normal(0, 80, wake.sum()),
                            r.uniform(150, 640, wake.sum())], 1)
        # particles: scattered around their puff
        self.x = each(c) + r.normal(0, 15, (n, 3))
        self.v = each(v) * r.uniform(0.86, 1.10, (n, 1)) + r.normal(0, 22, (n, 3))
        self.start = each(start) + 0.10 * r.random(n)
        self.tau = each(r.uniform(0.20, 0.48, PUFFS))[:, None]
        self.fall = r.uniform(0.5, 6, n)
        self.ground = ground
        self.x[:, 2] = ground(self.x[:, 0], self.x[:, 1]) + 2
        self.weight = each(r.uniform(0.5, 1.5, PUFFS))
        # swirl: six large and eight small divergence-free waves
        self.k = np.concatenate([r.normal(0, 1, (6, 3)) / 230, r.normal(0, 1, (8, 3)) / 80])
        self.phase = r.uniform(0, TAU, 14)
        am = r.normal(0, 1, (14, 3))
        self.amp = (np.cross(self.k / np.linalg.norm(self.k, axis=1, keepdims=True), am)
                    * np.r_[np.full(6, 17.0), np.full(8, 11.0)][:, None])
        self.omega = r.uniform(0.3, 1.1, 14)

    def step(self, t, h):
        on = t > self.start
        if not on.any():
            return
        X = self.x[on]
        V = self.v[on]
        fall = self.fall[on]
        swirl = (np.cos(X @ self.k.T + self.phase + self.omega * t) @ self.amp
                 * (0.55 + 0.45 * math.exp(-max(0, t - 2.2) / 3)))
        V += (swirl - np.stack([0 * fall, 0 * fall, fall], 1) - V) / self.tau[on] * h
        X = X + V * h
        g = self.ground(X[:, 0], X[:, 1]) + 4
        low = X[:, 2] < g
        X[low, 2] = g[low]
        V[low, 2] = np.abs(V[low, 2]) * 0.2
        self.x[on] = X
        self.v[on] = V

    def density(self, t, t0):
        """Grid at time t. Particles fade in, slowly fade out, and spread with time."""
        age = t - self.start
        on = age > 0
        if not on.any():
            return np.zeros(DIM, np.float32)
        w = self.weight[on] * np.clip(age[on] / 0.12, 0, 1) * np.exp(-age[on] / 11)
        return blur(deposit(self.x[on], w), 1.0 + 0.62 * math.sqrt(max(0, t - t0)))


def density_scale(D):
    """Factor that gives the reference frame the wanted optical depth from the side."""
    depth = D.sum(1) * VOXEL * 0.001
    return 1.15 / np.percentile(depth[depth > 0.12 * depth.max()], 80)


def simulate(out, wanted=None, frames=168, fps=24, t0=1.27, seed=6):
    """Run the cloud and save the wanted frames (0-based; all by default)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sim import ground
    folder = silt_folder(out)
    os.makedirs(folder, exist_ok=True)

    def path(i):
        return os.path.join(folder, f'{i + 1:04d}.npy')

    cloud = Cloud(ground, t0, seed)
    wanted = set(range(frames)) if wanted is None else set(wanted)
    sub = 3
    h = 1 / fps / sub
    scale = None
    waiting = {}                    # frames before the reference frame still need the scale
    for i in range(frames):
        for j in range(sub):
            cloud.step((i + j / sub) / fps, h)
        if i not in wanted and i != REFERENCE:
            continue
        D = cloud.density((i + 1) / fps, t0)
        if i == REFERENCE:
            scale = density_scale(D)
        if i in wanted:
            if scale is None:
                waiting[i] = D.astype(np.float16)
            else:
                np.save(path(i), D * scale)
    for i, D in waiting.items():
        np.save(path(i), D.astype(np.float32) * scale)
    peak = float(np.load(path(max(wanted))).max())
    print('silt frames', len(wanted), 'peak density', round(peak, 2))


def box_fade():
    """Fade to zero at the sides and the top, so the grid's box never shows."""
    edge = np.ones(DIM, np.float32)
    for axis in range(3):
        i = np.arange(DIM[axis])
        e = np.clip(np.minimum(i + (99 if axis == 2 else 0), DIM[axis] - 1 - i) / 10, 0, 1)
        edge *= e.reshape([-1 if a == axis else 1 for a in range(3)])
    return edge


def to_vdb(out):
    """Convert every .npy grid to .vdb and delete the .npy file."""
    import openvdb as vdb
    files = sorted(glob.glob(os.path.join(silt_folder(out), '*.npy')))
    edge = box_fade()
    for f in files:
        D = np.load(f).astype(np.float32)
        D = 16 * np.tanh(D / 16)
        D = D * edge
        D[D < 0.015] = 0
        grid = vdb.FloatGrid()
        grid.copyFromArray(D, tolerance=0.004)
        transform = vdb.createLinearTransform(VOXEL * 0.001)
        transform.postTranslate(tuple((ORIGIN + 0.5 * VOXEL) * 0.001))
        grid.transform = transform
        grid.name = 'density'
        grid.gridClass = vdb.GridClass.FOG_VOLUME
        vdb.write(f[:-4] + '.vdb', grids=[grid])
        os.remove(f)
    print('VDB', len(files), 'files')


def main():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    if len(a) < 2 or a[0] not in ('sim', 'vdb'):
        sys.exit(__doc__)
    if a[0] == 'sim':
        simulate(a[1], None if len(a) < 3 else [int(x) - 1 for x in a[2].split(',')])
    else:
        to_vdb(a[1])


if __name__ == '__main__':
    main()
