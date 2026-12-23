"""Wrap the skin and the suckers around a simulated motion and write point caches.

    python pipeline/bake.py <geo.npz> <motion.npz> <outdir> [first:last]

Blender plays the .pc2 files back, so nothing has to be simulated at render
time. Input is in millimetres; the caches are in metres. Only numpy is needed.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402
from geo import (EYE_C, EYE_R, MAX, MC, MZ, NECK, SIPH_A, SIPH_C,  # noqa: E402
                 eye_axes, sstep)
from sim import bell, ground, rot  # noqa: E402

UP = np.array([0, 0, 1.0])
CROWDING = 0.62                 # skin on the inside of a bend is squeezed beyond this


def breath_out(phase):
    """The short push of water out of the siphon in each breath."""
    return bell(0.60, 0.74, phase) * (1 - bell(0.80, 1.0, phase))


class Skin:
    """Holds everything that does not change over time; frame() poses one frame."""

    def __init__(self, g, m):
        self.g = {k: g[k] for k in g.files}
        g = self.g
        self.s = m['s'].astype(np.float32)
        self.N = self.s.shape[1]
        self.V = g['V'].astype(np.float32)
        self.A = g['A'].astype(np.float32)
        self.w1 = g['w1'].astype(np.float32)
        self._bind_arms(g)
        self._weigh_head(g)
        self._bind_eyes()
        self._bind_suckers(g)

    # -------------------------------------------------- set-up
    def _bind_arms(self, g):
        """Each vertex follows its first arm, its second arm, or a mix of both."""
        self.i0 = np.nonzero((self.A > 1e-4) & (self.w1 < 0.9999))[0]
        self.i1 = np.nonzero((self.A > 1e-4) & (self.w1 > 1e-4))[0]
        self.b0 = self.bind(g['k0'][self.i0].astype(int), g['s0'][self.i0])
        self.b1 = self.bind(g['k1'][self.i1].astype(int), g['s1'][self.i1])
        self.uv0 = (g['u0'][self.i0], self.V[self.i0, 2])
        self.uv1 = (g['u1'][self.i1], self.V[self.i1, 2])
        self.web0 = g['web'][self.i0]
        self.web1 = g['web'][self.i1]

    def _weigh_head(self, g):
        """How strongly each vertex follows the mantle, its collar and the siphon."""
        V = self.V
        along_neck = (V - NECK) @ MAX
        axis = SIPH_C - SIPH_A
        self.wm = (sstep(-16, 34, along_neck) * sstep(20, 34, V[:, 2])).astype(np.float32)
        siphon = (g['siph'] * sstep(0.02, 0.25, ((V - SIPH_A) @ axis) / (axis @ axis))).astype(np.float32)
        self.wm = self.wm * (1 - siphon) + 0.30 * siphon
        a = (V - MC) @ MAX
        w = (V - MC) @ MZ
        around = np.arctan2(np.abs(V[:, 1]), w + 5)
        self.am = a
        self.wbody = np.exp(-((a - 4) / 66) ** 4) * self.wm
        self.collar = (np.exp(-((a + 64) / 17) ** 2) * sstep(0.8, 1.5, around)
                       * sstep(24, 40, np.hypot(V[:, 1], w + 5)) * self.wm)
        self.sip = g['siph'] * sstep(0.12, 0.7, ((V - SIPH_A) @ axis) / (axis @ axis))

    def _bind_eyes(self):
        self.eyes = []
        for side in (1, -1):
            c = EYE_C * np.array([1, side, 1])
            n, h, up = eye_axes(side)
            d = np.linalg.norm(self.V - c, axis=1)
            i = np.nonzero(d < 29)[0]
            self.eyes.append((c, n, h, up, i, 1 - sstep(16.5, 28.0, d[i])))

    def _bind_suckers(self, g):
        S = g['suck']
        self.S = S
        self.sb = self.bind(S[:, 0].astype(int), S[:, 1])
        tilt = np.radians(23) * S[:, 4]                     # the two rows lean away from each other
        self.sax = (np.sin(tilt).astype(np.float32), -np.cos(tilt).astype(np.float32))
        r = np.random.default_rng(4)
        self.sj = r.normal(0, 0.11, (len(S), 2)).astype(np.float32)
        S[:, 6] *= 1 + 0.06 * r.normal(0, 1, len(S)).clip(-1.6, 1.6)
        self.grip = self.pulse = None

    def bind(self, k, s):
        """Catmull-Rom weights that place position s on arm k between four chain points."""
        N = self.N
        i = np.empty(len(s), int)
        f = np.empty(len(s), np.float32)
        for a in range(8):
            m = k == a
            j = np.clip(np.searchsorted(self.s[a], s[m]) - 1, 0, N - 2)
            i[m] = j
            f[m] = (s[m] - self.s[a][j]) / (self.s[a][j + 1] - self.s[a][j])
        f = np.clip(f, 0, 1.0).astype(np.float32)
        t2, t3 = f * f, f * f * f
        w = np.stack([-0.5 * t3 + t2 - 0.5 * f, 1.5 * t3 - 2.5 * t2 + 1,
                      -1.5 * t3 + 2 * t2 + 0.5 * f, 0.5 * t3 - 0.5 * t2], 1)
        base = k * N
        idx = np.stack([base + np.maximum(i - 1, 0), base + i, base + i + 1,
                        base + np.minimum(i + 2, N - 1)], 1)
        return idx, w.astype(np.float32), f

    # -------------------------------------------------- one frame
    def _load_arms(self, m, f):
        """Arm points, directions, thickness and curvature for frame f."""
        x = m['x'][f]
        self.X = x.reshape(-1, 3)
        self.Un = m['U'][f].reshape(-1, 3)
        self.Vn = m['V'][f].reshape(-1, 3)
        link = np.diff(self.s, axis=1)
        d = np.diff(x, axis=1)
        st = np.linalg.norm(d, axis=2) / link
        st = np.concatenate([st[:, :1], 0.5 * (st[:, 1:] + st[:, :-1]), st[:, -1:]], 1)
        st[:, :4] = 1
        for _ in range(2):
            st[:, 1:-1] = 0.25 * st[:, :-2] + 0.5 * st[:, 1:-1] + 0.25 * st[:, 2:]
        self.c = (np.clip(st, 0.6, 1.7) ** -0.5).reshape(-1).astype(np.float32)     # longer = thinner
        T = d / (np.linalg.norm(d, axis=2, keepdims=True) + 1e-9)
        curvature = np.zeros_like(x)
        mean_link = 0.5 * (link[:, 1:] + link[:, :-1])
        curvature[:, 1:-1] = np.diff(T, axis=1) / (mean_link * st[:, 1:-1])[..., None]
        self.kap = curvature.reshape(-1, 3)

    def on_arm(self, binding, u, v, extra=None):
        """Place points at (u, v) in the cross-section of their arm."""
        idx, w, f = binding
        C = sum(w[:, j, None] * self.X[idx[:, j]] for j in range(4))
        f1 = f[:, None]
        U = self.Un[idx[:, 1]] * (1 - f1) + self.Un[idx[:, 2]] * f1
        Vv = self.Vn[idx[:, 1]] * (1 - f1) + self.Vn[idx[:, 2]] * f1
        U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
        Vv /= np.linalg.norm(Vv, axis=1, keepdims=True) + 1e-9
        c = self.c[idx[:, 1]] * (1 - f) + self.c[idx[:, 2]] * f
        K = self.kap[idx[:, 1]] * (1 - f1) + self.kap[idx[:, 2]] * f1
        offset = (c * u)[:, None] * U + (c * v)[:, None] * Vv
        # on the inside of a tight bend, pull the skin in so it cannot fold through itself
        k = (K * offset).sum(1)
        squeeze = np.where(k > CROWDING,
                           (CROWDING + 0.27 * np.tanh((k - CROWDING) / 0.5)) / np.maximum(k, 1e-6), 1.0)
        offset *= squeeze[:, None]
        if extra is not None:
            offset += extra[:, None] * Vv
        return C + offset, U, Vv, c

    def _breathe(self, breath, amp, jet):
        """Mantle volume and collar for this moment of the breath."""
        P = self.V.astype(np.float64).copy()
        phase = breath % 1.0                                # slow fill, quicker push out
        b = bell(0, 0.58, phase) * (1 - bell(0.60, 1.0, phase))
        a = self.am
        radial = P - MC - a[:, None] * MAX
        centre = P - radial
        scale = (1 + self.wbody * (0.055 * amp * (2 * b - 1) - 0.235 * jet)
                 + self.collar * (0.13 * amp * (b - 0.35) - 0.10 * max(jet, 0) + 0.10 * max(-jet, 0)))
        P = centre + radial * scale[:, None]
        shorten = 0.05 * max(jet, 0) + 0.012 * amp * (b - 0.5)
        P -= (self.wm * np.clip(a + 60, 0, 150) * shorten)[:, None] * MAX
        return P

    def _move_siphon(self, P, breath, amp, jet, beta):
        """The siphon swells on each breath out and points back along the arms in a jet."""
        out = breath_out(breath % 1.0)
        ws = self.sip
        q = P - SIPH_A
        axis = SIPH_C - SIPH_A
        axis = axis / np.linalg.norm(axis)
        along = q @ axis
        radial = q - along[:, None] * axis
        q = along[:, None] * axis * 1 + radial * (1 + ws * (0.10 * out * amp + 0.22 * max(jet, 0)))[:, None]
        P = P + ((q + SIPH_A) - P) * (ws > 0)[:, None]
        jetting = min(1.0, max(beta / math.radians(52), 0))
        angle = 0.10 * math.sin(breath * 2.1) + 0.12 * out * amp
        if (abs(angle) + jetting) > 1e-3:
            R = rot([0, 1, 0], 0.42 * jetting) @ rot([0, 0, 1], angle + 0.10 * jetting)
            P += ((P - SIPH_A) @ R.T + SIPH_A - P) * ws[:, None]
        return P

    def _sway_mantle(self, P, beta, gamma):
        """Mantle pitch (beta) and lagging sideways sway (gamma), eased along the neck."""
        if abs(beta) > 1e-4:
            t = self.wm * beta
            c, s = np.cos(t), np.sin(t)
            q = P - NECK
            P = NECK + np.stack([q[:, 0] * c + q[:, 2] * s, q[:, 1], -q[:, 0] * s + q[:, 2] * c], 1)
        if abs(gamma) > 1e-4:
            t = self.wm * np.clip(gamma, -0.4, 0.4)
            c, s = np.cos(t), np.sin(t)
            q = P - NECK
            P = NECK + np.stack([q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c, q[:, 2]], 1)
        return P

    def _turn_eyes(self, P, H, p, blink):
        """Counter-roll each ball and its lids so the pupil stays level; close the lids."""
        eyes = []
        for c, n, h, up, i, w in self.eyes:
            look = H @ n
            level = np.cross(UP, look)
            level /= np.linalg.norm(level) + 1e-9
            psi = math.atan2(level @ (H @ up), level @ (H @ h))
            psi = max(-1.35, min(1.35, 0.94 * psi))
            q = P[i] - c
            o, x, y = q @ n, q @ h, q @ up
            if blink > 1e-3:
                near = ((o > 0) * sstep(0, 5, o)
                        * (1 - sstep(0.52, 1.12, np.sqrt((x / 17.5) ** 2 + (y / 15.0) ** 2))))
                y = y - near * blink * (y - 0.8 + 0.004 * x * x) * 0.88
                # lids slide over the ball, not through it
                r = np.sqrt(x ** 2 + y ** 2 + o ** 2)
                inside = (o > 2) & (r < EYE_R + 0.7)
                o = np.where(inside, np.sqrt(np.maximum((EYE_R + 0.7) ** 2 - x ** 2 - y ** 2, 0)), o)
            t = w * psi
            cos, sin = np.cos(t), np.sin(t)
            x2, y2 = x * cos - y * sin, x * sin + y * cos
            P[i] = c + o[:, None] * n + x2[:, None] * h + y2[:, None] * up
            axes = np.stack([H @ (h * math.cos(psi) + up * math.sin(psi)),
                             H @ (up * math.cos(psi) - h * math.sin(psi)), H @ n], 1)
            eyes.append((H @ c + p, axes))
        return eyes

    def _pose_arms(self, W, billow):
        """Blend the arm and web positions into the head positions W."""
        g = self.g
        on_arms = np.zeros_like(W)
        e0 = billow * 17.0 * self.web0 * sstep(40, 120, g['s0'][self.i0])
        e1 = billow * 17.0 * self.web1 * sstep(40, 120, g['s1'][self.i1])
        p0, *_ = self.on_arm(self.b0, *self.uv0, extra=e0.astype(np.float32))
        p1, *_ = self.on_arm(self.b1, *self.uv1, extra=e1.astype(np.float32))
        w0 = 1 - self.w1[self.i0]
        on_arms[self.i0] += p0 * w0[:, None]
        on_arms[self.i1] += p1 * self.w1[self.i1][:, None]
        A = self.A[:, None]
        W = W * (1 - A) + on_arms * A
        # rest on the sand instead of sinking in
        gz = ground(W[:, 0], W[:, 1]) + 0.4
        dz = W[:, 2] - gz
        W[:, 2] = np.where(dz < 2.0, gz + 2.0 * np.exp(np.clip(dz - 2.0, -30, 0) / 2.0), W[:, 2])
        return W

    def _pose_suckers(self):
        """Three points per sucker: base, tip of its X axis, tip of its own axis (length = diameter)."""
        S = self.S
        base, U, Vv, c = self.on_arm(self.sb, S[:, 2], S[:, 3])
        d = S[:, 6] * c
        axis = self.sax[0][:, None] * U + self.sax[1][:, None] * Vv
        Tn = np.cross(U, Vv)
        axis = axis + self.sj[:, :1] * Tn + self.sj[:, 1:] * U
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        X = Tn + S[:, 5][:, None] * U
        X -= axis * (X * axis).sum(1, keepdims=True)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        base = base - axis * (0.10 * d)[:, None]
        # a sucker that touches down spreads and seals; when it lifts it relaxes
        touch = (base[:, 2] - ground(base[:, 0], base[:, 1]) < 0.62 * d) & (axis[:, 2] < -0.35)
        if self.grip is None:
            self.grip = touch.astype(float)
            self.pulse = 0 * self.grip
        new = touch & (self.grip < 0.05)
        self.pulse = np.where(new, 1.0, self.pulse * 0.74)
        self.grip += (touch - self.grip) * np.where(touch, 0.42, 0.25)
        d = d * (1 + 0.10 * self.grip + 0.16 * self.pulse)
        low = ground(base[:, 0], base[:, 1]) + 0.10 * d
        base[:, 2] = np.maximum(base[:, 2], low)
        carriers = np.stack([base, base + X * d[:, None], base + axis * d[:, None]], 1).reshape(-1, 3)
        return carriers.astype(np.float32)

    def frame(self, m, f):
        """Skin vertices, sucker carriers and eyes for frame f, in millimetres."""
        H = m['H'][f].astype(np.float64)
        p = m['p'][f].astype(np.float64)
        breath, amp, jet, beta, gamma, billow = [
            float(m[k][f]) for k in ('breath', 'amp', 'jet', 'beta', 'gamma', 'billow')]
        blink = float(m['blink'][f]) if 'blink' in m else 0.0
        self._load_arms(m, f)
        P = self._breathe(breath, amp, jet)
        P = self._move_siphon(P, breath, amp, jet, beta)
        P = self._sway_mantle(P, beta, gamma)
        eyes = self._turn_eyes(P, H, p, blink)
        W = self._pose_arms((P @ H.T + p).astype(np.float32), billow)
        return W, self._pose_suckers(), eyes


def pc2(path, points, frames):
    """Open a PC2 point cache for writing and write its header."""
    f = open(path, 'wb')
    f.write(b'POINTCACHE2\0')
    np.array([1, points], '<i4').tofile(f)
    np.array([1.0, 1.0], '<f4').tofile(f)
    np.array([frames], '<i4').tofile(f)
    return f


def default_blinks(n, fps):
    """Rare, slow lid squeezes for motions that do not direct the eye."""
    blink = np.zeros(n)
    for t0 in (2.7, 8.6, 12.9):
        blink += [0.75 * bell(t0, t0 + 0.22, t) * (1 - bell(t0 + 0.26, t0 + 0.75, t))
                  for t in np.arange(n) / fps]
    return blink


def main(geo, motion, out, frames=None):
    """Bake the given frames (all by default) into <out>."""
    os.makedirs(out, exist_ok=True)
    m = dict(np.load(motion))
    n = len(m['x'])
    sim.set_rocks(m.get('rocks'))
    if 'blink' not in m:
        m['blink'] = default_blinks(n, float(m['fps']))
    skin = Skin(np.load(geo), m)
    frames = list(range(n)) if frames is None else list(frames)
    skin_file = pc2(os.path.join(out, 'skin.pc2'), len(skin.V), len(frames))
    sucker_file = pc2(os.path.join(out, 'suck.pc2'), len(skin.S) * 3, len(frames))
    eyes = []
    first = None
    for f in frames:
        W, C, e = skin.frame(m, f)
        (W * 0.001).astype('<f4').tofile(skin_file)
        (C * 0.001).astype('<f4').tofile(sucker_file)
        eyes.append([np.concatenate([c * 0.001, E.ravel()]) for c, E in e])
        if first is None:
            first = (W * 0.001, C * 0.001)
    skin_file.close()
    sucker_file.close()
    extra = {k: m[k][frames] for k in ('front', 'spike') if k in m}
    if 'rocks' in m:
        extra['rocks'] = m['rocks']
    np.savez(os.path.join(out, 'anim.npz'), **extra, eyes=np.array(eyes), p=m['p'][frames] * 0.001,
             H=m['H'][frames], first=first[0], firstc=first[1], fps=m['fps'], n=len(frames),
             jet=m['jet'][frames], breath=m['breath'][frames])
    print('baked', len(frames), 'frames', len(skin.V), 'verts')


if __name__ == '__main__':
    if len(sys.argv) < 4:
        sys.exit('usage: python bake.py <geo.npz> <motion.npz> <outdir> [first:last]')
    chosen = None
    if len(sys.argv) > 4:
        chosen = range(*[int(x) for x in sys.argv[4].split(':')])
    main(sys.argv[1], sys.argv[2], sys.argv[3], chosen)
