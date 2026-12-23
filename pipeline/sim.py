"""Move the octopus: eight soft arms solved with projective dynamics in water.

    python pipeline/sim.py <crawl|jet> <out.npz> [fps]

The six film shots live in shots.py and build on the classes in this file.
Units are millimetres and seconds. Only numpy is needed.

How it works
------------
``ArmSolver`` treats every arm as a chain of 84 points that resists stretching
and bending, feels water drag and gravity, and collides with the sand and with
the other arms. It knows nothing about behaviour.

A *performance* (``Crawl``, ``Jet``) decides, at every step, where the head
goes and what each arm wants: how much to curl, how long to be, which points to
hold on to. The solver then finds the pose that satisfies this best.

Ideas taken from published octopus research (links in CREDITS.md). They guided
the animation; this is not a validated model of an animal.

- An arm in stance plants a "foot" part way along; the piece between body and
  foot changes length (Levy 2015).
- There is no fixed gait: arms are recruited irregularly and most stay planted
  (Levy 2015, Huffard 2006).
- A reach is a bend that travels from base to tip (Gutfreund 1996).
- Stretch keeps volume: a longer arm is thinner.
- Head and pupils stay level while the mantle breathes.
- In a jet the mantle leads and the arms trail in a bundle.

What a performance returns from control()
-----------------------------------------
All arrays are (8 arms, N points).

stretch       wanted length factor (1 = rest length)
curl, sway    wanted curvature, in the up/down and the sideways plane of the arm
roll          wanted twist of the sucker side away from "facing the ground"
roll_hold     how firmly the twist is held
pull, target  strength and place of springs that pull points somewhere
beta          mantle pitch, radians
Optional: gravity, dragk, floor, fric, shoulder, shc, shw, stiff.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import ARM_LEN, ARM_PHI, MAX, NECK, S_BASE, arm_R, sstep  # noqa: E402

TAU = 2 * math.pi


# ==================================================================== the ground
def _sand_waves():
    """Random sine waves that make the sand relief: (kx, ky, phase, amplitude)."""
    rng = np.random.default_rng(21)
    waves = []
    for length, amplitude, n in ((1500, 11.0, 5), (620, 6.0, 7), (260, 2.6, 9), (120, 1.0, 11)):
        for _ in range(n):
            a = rng.uniform(0, 2 * math.pi)
            k = 2 * math.pi / (length * rng.uniform(0.7, 1.4))
            waves.append((k * math.cos(a), k * math.sin(a), rng.uniform(0, 6.28), amplitude / math.sqrt(n / 2)))
    return waves


_waves = _sand_waves()
_rocks = None


def set_rocks(rocks):
    """Put rocks on the seabed. Row: x, y, half length, half width, turn, height, seed."""
    global _rocks
    _rocks = None if rocks is None or len(rocks) == 0 else np.asarray(rocks, float)


def rock_height(x, y):
    """Height the rocks add to the sand at (x, y)."""
    h = 0.0 * np.asarray(x, float)
    if _rocks is None:
        return h
    for cx, cy, a, b, turn, height, seed in _rocks:
        dx, dy = x - cx, y - cy
        c, s = math.cos(turn), math.sin(turn)
        u, v = (dx * c + dy * s) / a, (-dx * s + dy * c) / b
        angle = np.arctan2(v, u)
        outline = (1 + 0.07 * np.sin(2 * angle + seed) + 0.05 * np.sin(3 * angle + 2.1 * seed)
                   + 0.03 * np.sin(5 * angle + 0.7 * seed))
        q = np.sqrt(u * u + v * v) * outline
        t = np.clip((1.0 - q) / 0.62, 0, 1)
        lump = (4.5 * np.sin(x * 0.023 + seed) * np.cos(y * 0.027 + 1.7 * seed)
                + 2.6 * np.sin(x * 0.071 - y * 0.058 + seed)
                + 1.4 * np.sin(x * 0.17 + 2 * seed) * np.sin(y * 0.15 - seed))
        h = np.maximum(h, (t * t * (3 - 2 * t)) * (height + lump))
    return h


def ground(x, y, rocks=True):
    """Seabed height in mm, shared by the simulation and the visible seabed."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    z = 0.0
    for kx, ky, phase, amplitude in _waves:
        z = z + amplitude * np.sin(kx * x + ky * y + phase)
    return z + rock_height(x, y) if rocks and _rocks is not None else z


# ==================================================================== small maths
def rot(axis, a):
    """3x3 rotation matrix about an axis by angle a (radians)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = math.cos(a), math.sin(a)
    x, y, z = axis
    return np.array([[c + x*x*(1-c), x*y*(1-c) - z*s, x*z*(1-c) + y*s],
                     [y*x*(1-c) + z*s, c + y*y*(1-c), y*z*(1-c) - x*s],
                     [z*x*(1-c) - y*s, z*y*(1-c) + x*s, c + z*z*(1-c)]])


def bell(a, b, t):
    """Smooth 0..1 move between times a and b (minimum jerk)."""
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def win(a, b, c, d, t):
    """Rise between a and b, fall between c and d."""
    return bell(a, b, t) * (1 - bell(c, d, t))


def unit(v, eps=1e-9):
    return v / (np.linalg.norm(v, axis=2, keepdims=True) + eps)


def lowpass(x, sigma):
    """Gaussian smoothing over frames. Removes solver chatter only."""
    r = int(3 * sigma + 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return sum(k[i] * p[i:i + len(x)] for i in range(2 * r + 1))


class Noise:
    """Smooth travelling noise over (arm, position, time)."""

    def __init__(self, rng, n=5, kmax=2.2, f=(0.05, 0.30)):
        self.k = rng.uniform(-kmax, kmax, (8, n))
        self.w = rng.uniform(*f, (8, n)) * TAU * rng.choice([-1, 1], (8, n))
        self.p = rng.uniform(0, TAU, (8, n))
        self.a = rng.uniform(0.6, 1.0, (8, n)) / math.sqrt(n / 2)

    def __call__(self, x, t):
        """x: (8, N) position along the arm 0..1, t: (8,) personal time of each arm."""
        arg = self.k[:, None] * x[..., None] * TAU + self.w[:, None] * t[:, None, None] + self.p[:, None]
        return (self.a[:, None] * np.sin(arg)).sum(-1)


# ==================================================================== the solver
class ArmSolver:
    """Eight chains of N points. Points 0-2 are fixed to the head, the rest are free."""
    N = 84

    def __init__(self, h=1 / 72):
        N = self.N
        self.h = h                                                      # time step, s
        # point spacing follows the taper so the tip can curl tightly
        q = np.linspace(0, 1, N - 3)
        x = 1 - (1 - q) ** 1.75
        x = 0.35 * q + 0.65 * x
        self.s = np.concatenate([np.tile([0.0, 13.0, 26.0], (8, 1)), S_BASE + x[None] * ARM_LEN[:, None]], 1)
        self.R = np.stack([arm_R(self.s[a], a) for a in range(8)])      # half width
        self.xi = np.clip((self.s - S_BASE) / ARM_LEN[:, None], 0, 1)   # 0 at the base, 1 at the tip
        self.l = np.diff(self.s, axis=1)                                # rest length of each link

        # mass, stiffness and drag all follow the thickness of the arm
        r = self.R / 22.0
        lm = np.pad(self.l, ((0, 0), (1, 1)), mode='edge')
        lm = 0.5 * (lm[:, 1:] + lm[:, :-1])
        self.m = r ** 2 * lm / 12.0
        self.stretch_stiffness = 2.5e5 * (0.5 * (r[:, 1:] + r[:, :-1])) ** 1.6 * 12.0 / self.l
        self.bend_stiffness = 5.0e5 * r[:, 1:-1] ** 3.0 * 12.0 / (0.5 * (self.l[:, 1:] + self.l[:, :-1])) + 25.0
        self.drag = 4.2 / r ** 0.55
        # centre height when resting on the suckers
        self.rad = 0.74 * self.R + 0.34 * self.R * np.clip(self.xi * 5, 0, 1)

        # first and second differences along the arm, and the constant system matrix
        D1 = np.zeros((8, N - 1, N))
        i = np.arange(N - 1)
        D1[:, i, i] = -1
        D1[:, i, i + 1] = 1
        D2 = np.zeros((8, N - 2, N))
        j = np.arange(N - 2)
        D2[:, j, j] = 1 / self.l[:, :-1]
        D2[:, j, j + 1] = -1 / self.l[:, :-1] - 1 / self.l[:, 1:]
        D2[:, j, j + 2] = 1 / self.l[:, 1:]
        self.D1, self.D2 = D1, D2
        K = (np.einsum('aki,ak,akj->aij', D1, self.stretch_stiffness, D1)
             + np.einsum('aki,ak,akj->aij', D2, self.bend_stiffness, D2))
        K[:, np.arange(N), np.arange(N)] += self.m / h ** 2
        self.K = K

        # state
        self.x = self.xprev = None                                      # (8, N, 3) positions
        self.theta = np.zeros((8, N))                                   # twist
        self.d0 = np.stack([np.cos(ARM_PHI), np.sin(ARM_PHI), 0 * ARM_PHI], 1)
        self.lam = np.ones((8, N))                                      # current length factor
        self.gravity = 420.0
        self.push = np.zeros((8, N, 3))                                 # collision targets and weights
        self.wpush = np.zeros((8, N))
        self.contact = np.zeros((8, N))                                 # 1 where a point touches the ground

    def settle_pose(self, H, p):
        """Start pose: arms straight out, resting on the ground."""
        base = self.s[:, :, None] * (self.d0 @ H.T)[:, None] + p
        base[..., 2] = np.maximum(base[..., 2] - np.clip(self.s - 40, 0, 90) * 0.45,
                                  ground(base[..., 0], base[..., 1]) + self.rad + 2)
        self.x = base
        self.xprev = base.copy()

    # -------------------------------------------------- frames
    def frames(self, x, H, roll, roll_hold):
        """Tangent T, sideways U and upward V at each point, twisted so suckers face the ground."""
        N = self.N
        T = unit(np.diff(x, axis=1))
        Tn = np.concatenate([T[:, :1], T[:, 1:] + T[:, :-1], T[:, -1:]], 1)
        Tn /= np.linalg.norm(Tn, axis=2, keepdims=True) + 1e-9
        # carry the "up" direction along the arm without adding twist
        V = np.empty_like(x)
        V[:, 0] = H[:, 2][None]
        t0 = Tn[:, 0]
        V[:, 0] -= t0 * (V[:, 0] * t0).sum(1, keepdims=True)
        V[:, 0] /= np.linalg.norm(V[:, 0], axis=1, keepdims=True)
        for i in range(1, N):
            a, b = Tn[:, i - 1], Tn[:, i]
            ab = a + b
            c = 2.0 / ((ab * ab).sum(1, keepdims=True) + 1e-9)
            v = V[:, i - 1]
            v = v - ab * (v * b).sum(1, keepdims=True) * c
            v = v - b * (v * b).sum(1, keepdims=True)
            V[:, i] = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        U = np.cross(V, Tn)

        theta = self._solve_twist(U, V, roll, roll_hold)
        self.theta = theta
        ct, st = np.cos(theta)[..., None], np.sin(theta)[..., None]
        return Tn, U * ct + V * st, V * ct - U * st

    def _solve_twist(self, U, V, roll, roll_hold):
        """Twist that turns V upwards, spread smoothly along the arm (tridiagonal solve)."""
        N = self.N
        up_axis = np.array([0, 0, 1.0])
        gv, gu = V @ up_axis, U @ up_axis
        horizontal = np.sqrt(gv ** 2 + gu ** 2)
        want = np.arctan2(-gu, gv) + roll
        c = self.theta + np.mod(want - self.theta + np.pi, TAU) - np.pi
        c = np.clip(c, -2.4, 2.4)
        w = roll_hold * horizontal
        kt = 9.0 * (self.R[:, 1:] / 22) ** 0.5 * 12 / self.l
        hold = np.full((8, N), 6.0) + w
        hold[:, :3] += 1e4
        rhs = 6.0 * self.theta + w * c
        # Thomas algorithm, vectorised over the arms
        off = -kt
        diag = hold.copy()
        diag[:, :-1] += kt
        diag[:, 1:] += kt
        cp = np.zeros((8, N))
        dp = np.zeros((8, N))
        cp[:, 0] = off[:, 0] / diag[:, 0]
        dp[:, 0] = rhs[:, 0] / diag[:, 0]
        for i in range(1, N):
            m = diag[:, i] - off[:, i - 1] * cp[:, i - 1]
            if i < N - 1:
                cp[:, i] = off[:, i] / m
            dp[:, i] = (rhs[:, i] - off[:, i - 1] * dp[:, i - 1]) / m
        for i in range(N - 2, -1, -1):
            dp[:, i] -= cp[:, i] * dp[:, i + 1]
        return dp

    # -------------------------------------------------- one step
    def _drift(self, ctl):
        """Where the points would go with inertia, drag and gravity alone."""
        h = self.h
        x = self.x
        v = (x - self.xprev) / h
        T = unit(np.gradient(x, axis=1))
        current = ctl.get('current', 0.0)
        relative = v - current
        along = T * (relative * T).sum(2, keepdims=True)
        across = relative - along
        drag_across = self.drag * ctl.get('dragk', 1.0)
        drag_along = drag_across * 0.35
        v2 = (along * np.exp(-drag_along * h)[..., None]
              + across * np.exp(-drag_across * h)[..., None] + current)
        y = x + h * v2
        y[..., 2] -= h * h * ctl.get('gravity', self.gravity)
        return y

    def _wanted_bend(self, ctl):
        """Curvature vectors from curl and sway, softly limited so arms cannot kink."""
        mean_link = 0.5 * (self.l[:, 1:] + self.l[:, :-1])
        curl, sway = ctl['curl'][:, 1:-1], ctl['sway'][:, 1:-1]
        limit = 0.78 / self.R[:, 1:-1]
        size = np.sqrt(curl ** 2 + sway ** 2) + 1e-9
        f = limit * np.tanh(size / limit) / size
        return ((curl * f)[..., None] * self.V[:, 1:-1]
                + (sway * f)[..., None] * self.U[:, 1:-1]) * mean_link[..., None]

    def _extra_stiffness(self, ctl):
        """The crown muscles stiffen when the web is flared against the water."""
        shoulder = ctl.get('shoulder', 1.0)
        extra = (shoulder - 1) * self.bend_stiffness * np.exp(
            -((self.s[:, 1:-1] - ctl.get('shc', 80)) / ctl.get('shw', 70)) ** 2)
        if 'stiff' in ctl:
            extra = extra + (ctl['stiff'][:, 1:-1] - 1) * self.bend_stiffness
        return extra, shoulder > 1.001 or 'stiff' in ctl

    def step(self, H, p, ctl, iters=9):
        """Advance one time step. H, p: head rotation and position."""
        h = self.h
        x = self.x
        N = self.N
        diagonal = np.arange(N)
        y = self._drift(ctl)
        self.lam += (ctl['stretch'] - self.lam) * (1 - math.exp(-h / 0.10))
        self.T, self.U, self.V = self.frames(x, H, ctl['roll'], ctl['roll_hold'])
        bend = self._wanted_bend(ctl)
        link_stretch = 0.5 * (self.lam[:, 1:] + self.lam[:, :-1])

        # the first three points are fixed to the head; performances and collisions pull on the rest
        fixed = np.zeros((8, N))
        fixed[:, 0] = fixed[:, 1] = 4e7
        fixed[:, 2] = 1.2e7
        root = self.s[:, :3, None] * (self.d0 @ H.T)[:, None] + p
        W = fixed + ctl['pull'] + self.wpush
        base = np.zeros_like(x)
        base[:, :3] = fixed[:, :3, None] * root
        base += ctl['pull'][..., None] * ctl['target'] + self.wpush[..., None] * self.push

        mh = self.m / h ** 2
        z = y.copy()
        z[:, :3] = root
        extra, has_extra = self._extra_stiffness(ctl)
        bend_force = np.einsum('aki,ak,akd->aid', self.D2, self.bend_stiffness + extra, bend)
        K = self.K + (np.einsum('aki,ak,akj->aij', self.D2, extra, self.D2) if has_extra else 0)

        for _ in range(iters):
            wanted = unit(np.diff(z, axis=1)) * (self.l * link_stretch)[..., None]
            rhs = (mh[..., None] * y + bend_force
                   + np.einsum('aki,ak,akd->aid', self.D1, self.stretch_stiffness, wanted) + base)
            weights = W.copy()
            if ctl.get('floor', True):
                floor = ground(z[..., 0], z[..., 1]) + self.rad * 0.92
                hit = z[..., 2] < floor + 0.6
                wc = np.where(hit, 5.0 * mh, 0.0)
                friction = (ctl.get('fric', 0.55) * (1 - 0.7 * sstep(0.45, 0.85, self.xi)))[..., None]
                q = z * (1 - friction) + x * friction
                q[..., 2] = np.maximum(z[..., 2], floor)
                rhs += wc[..., None] * q
                weights = weights + wc
            A = np.array(K)
            A[:, diagonal, diagonal] += weights
            z = np.linalg.solve(A, rhs)
        self.xprev = x
        self.x = z
        self.contact = (z[..., 2] < ground(z[..., 0], z[..., 1]) + self.rad * 1.15).astype(float)
        self.collide(H, p, ctl)

    def collide(self, H, p, ctl):
        """Keep arms out of each other, the head and the mantle (acts in the next step)."""
        x = self.x
        idx = np.arange(5, self.N, 2)                       # every second point is enough
        X = x[:, idx].reshape(-1, 3)
        R = (0.93 * self.R[:, idx]).reshape(-1)
        arm = np.repeat(np.arange(8), len(idx))
        s = self.s[:, idx].reshape(-1)
        D = X[:, None] - X[None]
        dist = np.sqrt((D * D).sum(2)) + 1e-6
        reach = R[:, None] + R[None]
        same = arm[:, None] == arm[None]
        ok = ~same | (np.abs(s[:, None] - s[None]) > 2.6 * reach)
        joined = (~same) & (np.minimum(s[:, None], s[None]) < 105)      # the web joins the arms here
        overlap = np.where(ok & ~joined, np.maximum(reach - dist, 0), 0)
        push = ((D / dist[..., None]) * (overlap * 0.55)[..., None]).sum(1)
        touching = overlap.max(1) > 0
        length = np.linalg.norm(push, axis=1, keepdims=True)
        push *= np.minimum(1, 12 / (length + 1e-6))
        P = np.zeros((8, self.N, 3))
        W = np.zeros((8, self.N))
        P[:, idx] = push.reshape(8, -1, 3)
        W[:, idx] = touching.reshape(8, -1)

        # mantle and head as one ellipsoid
        pitch = rot([0, 1, 0], ctl.get('beta', 0))
        centre = p + H @ (NECK + pitch @ (MAX * 74))
        axis = H @ pitch @ MAX
        q = x - centre
        along = q @ axis
        across = q - along[..., None] * axis
        k = np.sqrt((along / (84 + self.R)) ** 2 + ((across ** 2).sum(-1)) / (56 + self.R) ** 2) + 1e-6
        m = (k < 1) & (self.s > 75)
        P[m] += (q * (1 / k - 1)[..., None])[m] * 0.6
        W[m] = 1
        self.push = x + P
        self.wpush = W * 3.0 * self.m / self.h ** 2


# ==================================================================== performances
FOOT = np.array([.36, .39, .40, .37, .38, .38, .40, .35])       # where each arm plants its foot, 0..1
SIDE = np.array([1, 1, -1, 1, -1, 1, -1, -1.0])                 # which way each arm rolls
ROLL_DEGREES = [62, 40, 48, 30, 35, 52, 46, 70]


def tip_curl_profile(o, tip):
    """Share of the tip curl at each point; sums to 1 along the arm."""
    profile = tip * (0.35 + o.xi ** 3)
    profile /= (profile[:, 1:] * o.l).sum(1, keepdims=True)
    return profile


def shoulder_slope(s):
    """Curvature that takes a resting arm off the crown and down to the ground."""
    return (np.exp(-((s - 62) / 26.0) ** 2) * 0.0085
            - np.exp(-((s - 150) / 40.0) ** 2) * 0.0042)


class Crawl:
    """Rest and breathe, then a curious reach, then an irregular crawl."""
    dur = 15.0
    title = 'crawl'

    def __init__(self, o, seed=11):
        self.o = o
        r = self.r = np.random.default_rng(seed)
        self.curl_noise = Noise(r, 5, 1.6, (0.05, 0.22))
        self.sway_noise = Noise(r, 5, 1.6, (0.05, 0.20))
        self.roll_noise = Noise(r, 4, 0.8, (0.03, 0.10))
        self.pt = r.uniform(0, 50, 8)                           # personal clock of each arm
        self.act = r.uniform(0.2, 0.6, 8)                       # and how fast it runs
        # habitual tip posture: curled upwards with the suckers outside
        self.curl = np.array([5.4, 6.6, 4.2, 5.2, 3.6, 5.6, 4.6, 6.8])     # total turn, rad
        self.rollp = np.radians(ROLL_DEGREES) * SIDE
        self.swayu = np.array([0.5, -0.6, 0.55, 0.3, -0.4, -0.55, 0.6, -0.5])
        # stepping
        self.state = ['stance'] * 8
        self.t0 = np.full(8, -9.0)                              # when the current state began
        self.tnext = r.uniform(4.4, 7.5, 8)                     # earliest next step
        self.sf = S_BASE + ARM_LEN * FOOT                       # foot position along the arm
        self.warm = True                                        # True while settling before the clip
        self.synced = np.zeros(8, bool)
        self.az = ARM_PHI + r.normal(0, 0.07, 8)
        self.foot = None
        self.swing_target = None
        self.swing = {}
        self.ax = np.zeros((8, o.N, 3))                         # where each sucker holds on
        self.aw = np.zeros((8, o.N))                            # and how firmly, 0..1
        self.lamp = np.ones(8)
        self.breath_ph = 0.0
        self.jit = r.normal(0, 1, (8, 2))
        # the reach: which arm, and when it starts, arrives and ends
        self.reach_arm = 7
        self.rt = (1.9, 3.15, 5.0)

    # ------------------------------------------------ body path
    def speed(self, t):
        """Forward speed: still, then moving off with uneven pushes."""
        v = 58.0 * bell(4.6, 6.0, t)
        return v * (0.62 + 0.38 * math.sin(TAU * 0.41 * t + 0.6) * math.sin(TAU * 0.17 * t + 1.0)
                    + 0.22 * math.sin(TAU * 0.73 * t))

    def head(self, t, dt):
        """Head rotation and position at time t."""
        if not hasattr(self, 'P'):
            self.P = np.array([0.0, 0.0])
        heading = 0.10 + 0.20 * math.sin(TAU * 0.045 * t)
        speed = max(0.0, self.speed(t))
        self.P = self.P + speed * dt * np.array([math.cos(heading), math.sin(heading)])
        self.vel = speed * np.array([math.cos(heading), math.sin(heading), 0])
        self.yaw = 0.10 * math.sin(TAU * 0.06 * t + 0.5) - 0.10 * win(1.4, 2.4, 4.4, 5.6, t)
        z = (ground(*self.P) + 43 + 2.0 * math.sin(TAU * 0.29 * t + 1) + 4.0 * win(1.5, 2.5, 4.0, 5.2, t)
             + 5 * bell(4.6, 6.0, t) + 3.0 * math.sin(TAU * 0.47 * t) * bell(4.8, 6.0, t))
        pitch = 0.035 * math.sin(TAU * 0.21 * t) + 0.05 * bell(4.6, 6.0, t)
        roll = 0.025 * math.sin(TAU * 0.27 * t + 2)
        H = rot([0, 0, 1], self.yaw) @ rot([0, 1, 0], pitch) @ rot([1, 0, 0], roll)
        return H, np.array([self.P[0], self.P[1], z])

    def home(self, a, p, lead=0.0):
        """Comfortable place for the foot of arm a, ``lead`` seconds ahead."""
        r = 0.88 * (self.sf[a] - S_BASE) + S_BASE + 12 * self.jit[a, 0]
        az = self.az[a] + self.yaw + 0.10 * self.jit[a, 1]
        q = np.array([p[0] + r * math.cos(az), p[1] + r * math.sin(az)]) + self.vel[:2] * lead
        return np.array([q[0], q[1], ground(*q)])

    # ------------------------------------------------ stepping
    def _choose_steps(self, t, p, basep):
        """Start and finish steps. At most three arms swing, and rarely two neighbours."""
        swinging = [a for a in range(8) if self.state[a] == 'swing']
        for a in range(8):
            if self.state[a] == 'stance':
                rel = self.foot[a][:2] - p[:2]
                ratio = np.linalg.norm(self.foot[a] - basep[a]) / (self.sf[a] - S_BASE)
                off = abs(np.mod(math.atan2(rel[1], rel[0]) - self.az[a] - self.yaw + math.pi, TAU) - math.pi)
                need = max((ratio - 1.00) / 0.22, (0.74 - ratio) / 0.12, (off - 0.32) / 0.24)
                neighbour = self.state[(a + 1) % 8] == 'swing' or self.state[(a - 1) % 8] == 'swing'
                go = ((need > 1 or (t > self.tnext[a] and need > 0.35)) and len(swinging) < 3
                      and not (neighbour and need < 1.5))
                if a == self.reach_arm and t < self.rt[2] + 0.6:
                    go = False
                if go and t > 4.4:
                    self.state[a] = 'swing'
                    self.t0[a] = t
                    self.jit[a] = self.r.normal(0, 1, 2)
                    duration = self.r.uniform(0.70, 1.05)
                    self.swing[a] = (self.foot[a].copy(), duration, self.r.uniform(26, 52))
                    swinging.append(a)
            elif t - self.t0[a] >= self.swing[a][1]:
                self.state[a] = 'stance'
                self.synced[a] = False
                self.foot[a] = self.swing_target[a]
                self.t0[a] = t
                self.tnext[a] = t + self.r.uniform(1.1, 2.6)
                self.aw[a] = 0

    def _foot_zone(self, a):
        """1 on the stretch of arm whose suckers hold the ground, fading out at both ends."""
        return np.exp(-(np.clip(np.abs(self.o.s[a] - (self.sf[a] + 26)) - 42, 0, None) / 16.0) ** 2)

    def _hold_foot(self, a, basep, mh, pull, target):
        """Stance: suckers grab one after another, where they touch. Returns the arm's length factor."""
        o = self.o
        dt = o.h
        zone = self._foot_zone(a)
        if self.warm:
            self.aw[a] = 0
        touching = o.contact[a] > 0
        new = (zone > 0.25) & touching & (self.aw[a] == 0) & (not self.warm)
        self.ax[a][new] = o.x[a][new]
        self.aw[a] = np.where((not self.warm) & (zone > 0.25) & (touching | (self.aw[a] > 0)),
                              np.minimum(self.aw[a] + dt / 0.25, 1), np.maximum(self.aw[a] - dt / 0.2, 0))
        pull[a] = self.aw[a] * zone * 9 * mh[a]
        target[a] = self.ax[a]
        j = np.argmin(np.abs(o.s[a] - self.sf[a]))
        if self.aw[a].max() < 0.3:                          # still coming down: ease the foot to its hold
            near = slice(j - 1, j + 2)
            pull[a, near] += 0.35 * mh[a, near]
            target[a, near] = (self.foot[a] + np.array([0, 0, 1.0]) * o.rad[a][:, None])[near]
        if self.aw[a].max() > 0.3 and not self.synced[a]:
            self.foot[a] = [o.x[a, j, 0], o.x[a, j, 1], ground(o.x[a, j, 0], o.x[a, j, 1])]
            self.synced[a] = True
        D = np.linalg.norm(self.foot[a] + [0, 0, 14] - basep[a])
        return np.clip((D * 1.045 + 5) / (self.sf[a] - S_BASE), 0.70, 1.42)

    def _swing_foot(self, a, t, p, basep, mh, pull, target):
        """Swing: peel off, arc over the ground, land ahead. Returns the arm's length factor."""
        o = self.o
        s = o.s[a]
        zone = self._foot_zone(a)
        start, duration, lift = self.swing[a]
        u = (t - self.t0[a]) / duration
        self.swing_target[a] = self.home(a, p, lead=duration * (1 - u) + 1.7)
        e = bell(0.10, 1.0, u)
        q = start * (1 - e) + self.swing_target[a] * e
        q = q + np.array([0, 0, lift * math.sin(math.pi * min(1, u * 1.05)) ** 1.3 if u < 0.95 else 0])
        j = np.argmin(np.abs(s - self.sf[a]))
        w = np.exp(-((np.arange(o.N) - j) / 4.0) ** 2)
        pull[a] = w * 0.55 * mh[a] * bell(0.0, 0.25, u)
        target[a] = o.x[a] + (q + [0, 0, o.rad[a, j]] - o.x[a, j])
        # suckers let go from the outside in
        peel = np.clip(1 - u * 5 + 1.2 * (self.sf[a] - s) / 120, 0, 1) * (self.aw[a] > 0)
        pull[a] += peel * zone * 5 * mh[a] * (u < 0.3)
        target[a] = np.where((peel * (u < 0.3) > 0.05)[:, None], self.ax[a], target[a])
        D = np.linalg.norm(q - basep[a])
        return np.clip(D * 1.05 / (self.sf[a] - S_BASE), 0.70, 1.2) * (1 - 0.10 * math.sin(math.pi * u))

    # ------------------------------------------------ muscle tone
    def _muscle_tone(self):
        """Where each arm wants to bend and roll when nothing else is asked of it."""
        o = self.o
        xi, s, pt = o.xi, o.s, self.pt
        arms = np.arange(8)
        inv = 1 / o.R
        dist = sstep(0.36, 0.72, xi)
        tip = sstep(0.50, 0.92, xi)
        spiral = self.curl[:, None] * (0.80 + 0.35 * np.sin(0.45 * pt + arms))[:, None]
        curl = (spiral * tip_curl_profile(o, tip) * (1 + 0.45 * np.sin(0.9 * pt + 2.1 * arms))[:, None]
                + 0.16 * inv * dist * self.curl_noise(xi, pt))
        sway = (0.075 * inv * (0.35 + dist) * self.sway_noise(xi, pt) * sstep(0.12, 0.35, xi)
                + (self.swayu / (0.35 * ARM_LEN))[:, None]
                * np.sin(math.pi * np.clip((xi - 0.25) / 0.6, 0, 1)) * 1.3)
        curl = curl - shoulder_slope(s)
        roll = self.rollp[:, None] * sstep(0.28, 0.62, xi) + 0.30 * self.roll_noise(xi, pt) * dist
        roll_hold = 5.0 * (0.25 + o.contact)
        return curl, sway, roll, roll_hold

    def _reach(self, t, H, p, mh, ctl):
        """The curious reach: a bend travels out along one arm, suckers leading."""
        o = self.o
        N = o.N
        a = self.reach_arm
        t1, t2, t3 = self.rt
        g = win(t1 - 0.7, t1, t3, t3 + 0.9, t)              # blend with the normal behaviour
        if g <= 0:
            return
        xi, s = o.xi[a], o.s[a]
        inv = 1 / o.R[a]
        tip = sstep(0.50, 0.92, xi)
        pull, target, stretch_ = ctl['pull'], ctl['target'], ctl['stretch']
        curl, sway, roll, roll_hold = ctl['curl'], ctl['sway'], ctl['roll'], ctl['roll_hold']

        aim = H @ np.array([math.cos(-0.30), math.sin(-0.30), 0.10])
        aim /= np.linalg.norm(aim)
        u = bell(t1, t2, t)
        bend_at = 0.17 + 0.62 * u                           # position of the bend, 0..1
        stretch = 1 + 0.24 * u * (1 - 0.35 * bell(t2 + 0.3, t3, t))
        # the part behind the bend follows a gently curved line
        root = p + s[3] * (o.d0[a] @ H.T)
        Ls = np.concatenate([[0], np.cumsum(o.l[a, 3:] * stretch)])
        rise = (26 + 8 * math.sin(1.7 * t)) * np.sin(np.clip(Ls / Ls[-1] / 0.8, 0, 1.3) * math.pi)
        drift = (20 + 10 * math.sin(1.1 * t + 1)) * np.sin(np.clip(Ls / Ls[-1], 0, 1) * 1.5 * math.pi)
        line = (root + aim * Ls[:, None] + np.array([0, 0, 1.0]) * rise[:, None]
                + (H @ np.array([0, 1.0, 0])) * drift[:, None])
        behind = np.zeros(N)
        behind[3:] = sstep(0.045, -0.045, xi[3:] - bend_at) * sstep(40, 100, s[3:])
        wander = bell(t2, t2 + 0.5, t)                      # afterwards the tip explores
        pull[a] = pull[a] * (1 - g) + g * behind * mh[a] * (0.55 - 0.42 * wander * sstep(0.35, 0.8, xi))
        target[a, 3:] = target[a, 3:] * (1 - g) + g * line if g < 1 else line
        self.aw[a] = 0 if g > 0.2 else self.aw[a]

        bend = np.exp(-((xi - bend_at) / 0.05) ** 2)
        turn = 2.7 * (1 - bell(0.80, 1.0, u) * 0.60)
        kb = turn * bend / max(1e-6, (bend[1:] * o.l[a]).sum())
        ahead = sstep(0.02, 0.10, xi - bend_at)
        curl[a] = curl[a] * (1 - g) + g * (
            kb + 0.35 * curl[a] * ahead + wander * tip * inv * 0.36 * np.sin(TAU * (0.55 * t - 1.3 * xi)))
        sway[a] = sway[a] * (1 - g) + g * (
            0.35 * sway[a] * ahead + wander * tip * inv * 0.22 * np.sin(TAU * (0.38 * t - 0.9 * xi) + 1))
        stretch_[a] = stretch_[a] * (1 - g) + g * (1 + (stretch - 1) * behind)
        roll[a] *= (1 - g)
        roll_hold[a] = roll_hold[a] * (1 - g) + g * 3.0
        # when it is over, the arm steps back down
        if t > t3 + 0.5 and self.state[a] == 'stance' and self.t0[a] < t3:
            self.state[a] = 'swing'
            self.t0[a] = t
            j = np.argmin(np.abs(s - self.sf[a]))
            f = o.x[a, j].copy()
            f[2] = ground(f[0], f[1])
            self.swing[a] = (f, 1.0, 20.0)

    # ------------------------------------------------ everything together
    def control(self, t, H, p):
        o = self.o
        N, dt, s = o.N, o.h, o.s
        if self.foot is None:
            self.foot = np.stack([self.home(a, p) for a in range(8)])
            self.swing_target = self.foot.copy()
        # personal clocks run in bursts: arms rest, then stir
        arms = np.arange(8)
        pace = np.clip(1.0 + 1.2 * np.sin(TAU * 0.09 * t * (1 + 0.13 * arms) + 1.9 * arms), 0.22, 2.1)
        self.act += (pace - self.act) * dt * 1.5
        self.pt += dt * self.act * (1 + 0.6 * bell(4.6, 6, t))

        basep = p + (s[:, 3:4] * (o.d0 @ H.T))
        self._choose_steps(t, p, basep)

        pull = np.zeros((8, N))
        target = np.zeros((8, N, 3))
        stretch = np.ones((8, N))
        mh = o.m / dt ** 2
        for a in range(8):
            if self.state[a] == 'stance':
                length = self._hold_foot(a, basep, mh, pull, target)
            else:
                length = self._swing_foot(a, t, p, basep, mh, pull, target)
            self.lamp[a] += (length - self.lamp[a]) * (1 - math.exp(-dt / 0.16))
            between = sstep(40, 85, s[a]) * (1 - sstep(self.sf[a] - 15, self.sf[a] + 55, s[a]))
            stretch[a] = 1 + (self.lamp[a] - 1) * between

        curl, sway, roll, roll_hold = self._muscle_tone()
        ctl = dict(stretch=stretch, curl=curl, sway=sway, roll=roll, roll_hold=roll_hold,
                   pull=pull, target=target)
        self._reach(t, H, p, mh, ctl)

        self.breath_ph += dt * (0.31 + 0.13 * bell(4.8, 7.0, t))
        beta = 0.05 * math.sin(TAU * 0.11 * t) - 0.06 * bell(4.4, 5.4, t)
        self.info = dict(breath=self.breath_ph, amp=1.0, jet=0.0, beta=beta, billow=0.0)
        return dict(ctl, beta=beta)


class Jet:
    """Gather, launch, jet pulses with trailing arms, then flare the web and settle."""
    dur = 11.0
    title = 'jet'

    def __init__(self, o, seed=5):
        self.o = o
        r = self.r = np.random.default_rng(seed)
        self.curl_noise = Noise(r, 5, 1.2, (0.10, 0.35))
        self.sway_noise = Noise(r, 5, 1.2, (0.10, 0.35))
        self.pt = r.uniform(0, 50, 8)
        self.curl = np.array([5.0, 5.6, 4.2, 5.0, 3.8, 5.4, 4.6, 6.0])
        self.P = np.array([0.0, 0.0, 50.0])
        self.v = np.zeros(3)
        self.pit = 0.0
        self.breath_ph = 0.2
        self.pulses = [1.25, 2.35, 3.45]            # start of each jet, s
        self.land = 4.45
        self.thrust = 2750.0
        self.holds = None                           # where the suckers hold before the launch
        self.landing_start = {}

    def pulse(self, t):
        """Mantle contraction 0..1, thrust, and the intake just before each pulse."""
        contraction = thrust = 0.0
        for i, t0 in enumerate(self.pulses):
            contraction = max(contraction, bell(t0, t0 + 0.24, t) * (1 - bell(t0 + 0.26, t0 + 0.95, t)))
            thrust += (1.0 if i == 0 else 0.62) * win(t0 + 0.02, t0 + 0.10, t0 + 0.16, t0 + 0.34, t)
        intake = 0
        for t0 in self.pulses:
            intake = max(intake, win(t0 - 0.45, t0 - 0.12, t0, t0 + 0.12, t))
        return contraction, thrust, intake

    def head(self, t, dt):
        """Fly the head: thrust, drag and a soft landing."""
        _, thrust, _ = self.pulse(t)
        flare = bell(self.land - 0.2, self.land + 1.1, t)
        # pitch: 0 = sitting, about 80 degrees = streamlined, mantle first
        self.pit = math.radians(78) * bell(0.95, 1.75, t) * (1 - bell(self.land - 0.1, self.land + 2.6, t))
        steep = max(self.pit, 0.5)
        direction = np.array([-math.sin(steep), 0.10, math.cos(steep) * 0.9 + 0.10])
        direction /= np.linalg.norm(direction)
        drag = 1.15 + 2.6 * flare
        acc = direction * thrust * self.thrust - self.v * drag
        acc[2] -= 75 * bell(1.4, 2.4, t) + 130 * flare * bell(self.land + 0.4, self.land + 1.8, t)
        g = ground(self.P[0], self.P[1]) + 43
        crouch = 13 * win(0.45, 0.95, 1.15, 1.35, t)
        if t < self.pulses[0]:
            self.v *= 0
            self.P[2] = g - crouch
        else:
            self.v = self.v + acc * dt
            self.P = self.P + self.v * dt
            soft = np.clip((g + 55 - self.P[2]) / 55, 0, 1)
            if t > self.land and soft > 0:
                self.v *= math.exp(-dt * 5.5 * soft)
                self.v[2] += (g - self.P[2]) * 26 * dt * soft
        self.flare = flare
        roll = 0.10 * math.sin(TAU * 0.35 * t) * bell(1.3, 2, t) * (1 - flare)
        H = rot([1, 0, 0], roll) @ rot([0, 1, 0], -self.pit)
        return H, self.P.copy()

    def _land(self, t, p, settle, mh, pull, target):
        """Every arm looks for its own patch of sand, one after another."""
        o = self.o
        s = o.s
        sf = S_BASE + ARM_LEN * FOOT
        delay = np.array([0.0, 0.35, 0.55, 0.9, 0.75, 0.5, 0.2, 0.1])
        for a in range(8):
            j = np.argmin(np.abs(s[a] - sf[a]))
            start = self.land + 0.45 + 0.6 * delay[a]
            w = np.exp(-((np.arange(o.N) - j) / 5.0) ** 2) * bell(start, start + 0.5, t)
            if t > start and a not in self.landing_start:
                self.landing_start[a] = o.x[a, j] - p
            r = (0.90 * (sf[a] - S_BASE) + S_BASE) * (0.72 + 0.28 * bell(self.land + 1.0, self.land + 3.0, t))
            q = np.array([p[0] + r * math.cos(ARM_PHI[a]), p[1] + r * math.sin(ARM_PHI[a]), 0.0])
            q[2] = max(ground(q[0], q[1]) + o.rad[a, j], p[2] - 70 - 55 * (1 - settle))
            hold = 1 - 0.85 * settle
            if a in self.landing_start:
                e = bell(start, start + 2.5, t)
                q = ((p + self.landing_start[a]) * (1 - e) + q * e
                     + np.array([0, 0, -30.0]) * math.sin(math.pi * e))
            q[2] = max(q[2], ground(q[0], q[1]) + o.rad[a, j])
            pull[a] = pull[a] + 0.42 * mh[a] * w * hold
            target[a] = np.where((w > 1e-3)[:, None], o.x[a] + (q - o.x[a, j]), target[a])

    def control(self, t, H, p):
        o = self.o
        s, xi, N, dt = o.s, o.xi, o.N, o.h
        contraction, _, intake = self.pulse(t)
        flare = self.flare
        self.pt += dt * (0.7 + 0.5 * flare)
        streamlined = bell(0.9, 1.7, t) * (1 - flare)
        settle = bell(self.land + 2.6, self.land + 4.4, t)
        sit = (1 - bell(0.9, 1.5, t)) + settle
        inv = 1 / o.R
        tip = sstep(0.5, 0.92, xi)
        dist = sstep(0.3, 0.7, xi)

        curl = (self.curl[:, None] * tip_curl_profile(o, tip) * (sit * 0.9 + 0.12)
                + 0.07 * inv * dist * self.curl_noise(xi, self.pt) * (1 - 0.6 * streamlined))
        sway = 0.06 * inv * dist * self.sway_noise(xi, self.pt) * (1 - 0.6 * streamlined)
        # gathered: the shoulder turns the arms back, tighter on each contraction
        bend = np.exp(-((s - 66) / 24.0) ** 2)
        bend = bend / (bend[:, 1:] * o.l).sum(1, keepdims=True)
        angle = math.radians(74 + 12 * contraction - 20 * intake)
        open_angle = math.radians(20)
        curl = (curl - shoulder_slope(s) * np.clip(sit, 0, 1)
                - bend * (angle * streamlined + open_angle * flare * (1 - settle)))
        # parachute: arms arch down at the ends like umbrella ribs
        curl -= flare * (1 - settle) * 0.0016 * sstep(100, 220, s) * (1 - tip)

        stretch = (1 + 0.10 * streamlined * sstep(40, 120, s) * (1 - tip)
                   - 0.10 * win(0.4, 0.9, 1.1, 1.35, t) * sstep(40, 90, s) * (1 - sstep(200, 320, s))
                   + 0.22 * win(1.15, 1.35, 1.5, 1.8, t) * sstep(40, 90, s) * (1 - sstep(200, 320, s)))
        roll = (np.radians(ROLL_DEGREES)[:, None] * SIDE[:, None] * sstep(0.28, 0.62, xi)
                * np.clip(sit, 0, 1))
        roll_hold = 5.0 * o.contact * np.clip(sit, 0, 1) + 0.0

        pull = np.zeros((8, N))
        target = np.zeros((8, N, 3))
        mh = o.m / dt ** 2
        if self.holds is None and t > 0.25:
            self.holds = o.x.copy()
        if self.holds is not None and t < 1.45:     # suckers hold until the push-off peels them away
            zone = np.exp(-(np.clip(np.abs(s - 330) - 50, 0, None) / 20) ** 2)
            release = 1 - bell(1.28, 1.42, t - 0.08 * (xi - 0.4))
            pull = 5 * mh * zone * release * o.contact.clip(0, 1)
            target = self.holds
        if t > self.land + 0.5:
            self._land(t, p, settle, mh, pull, target)

        self.breath_ph += dt * 0.35                 # breathing continues between pulses
        self.info = dict(
            breath=self.breath_ph, amp=1 - bell(0.8, 1.2, t) * (1 - settle), jet=contraction - 0.45 * intake,
            beta=math.radians(52) * bell(0.95, 1.7, t) * (1 - bell(self.land, self.land + 2.6, t)),
            billow=flare * (1 - settle) + 0.15 * intake * streamlined)
        air = bell(1.2, 1.5, t) * (1 - settle)
        return dict(stretch=stretch, curl=curl, sway=sway, roll=roll, roll_hold=roll_hold,
                    pull=pull, target=target, beta=self.info['beta'],
                    gravity=420 * (1 - 0.75 * air), dragk=(1.0 - 0.62 * flare * (1 - settle)),
                    shoulder=1 + 2.2 * flare * (1 - settle))


# ==================================================================== run and record
REG = dict(crawl=Crawl, jet=Jet)        # name -> performance; shots.py adds the film shots
RECORDED = ('x', 'U', 'V', 'lam', 'H', 'p', 'breath', 'amp', 'jet', 'beta', 'gamma', 'billow', 'contact')
OPTIONAL = ('blink', 'front', 'spike')


def warm_up(o, perf, H, p):
    """Let the arms find their resting shape before the clip starts (5 s)."""
    n = int(5.0 / o.h)
    for i in range(n):
        if hasattr(perf, 'act'):
            perf.act[:] = 0.3
        if hasattr(perf, 'warm'):
            perf.warm = i < n * 0.8
        ctl = perf.control(0.0, H, p)
        if i < n * 0.75:
            ctl['fric'] = 0.0
        o.step(H, p, ctl, iters=7)
    if hasattr(perf, 'breath_ph'):
        perf.breath_ph = 0.2


class MantleSway:
    """The mantle is a soft bag of water: it lags behind turns and starts."""

    def __init__(self, p):
        self.angle = 0.0
        self.rate = 0.0
        self.yaw0 = 0.0
        self.p = p.copy()
        self.v = np.zeros(3)

    def update(self, H, p, h, use_yaw):
        yaw = math.atan2(H[1, 0], H[0, 0]) if use_yaw else 0.0
        vel = (p - self.p) / h
        self.p = p.copy()
        self.v += (vel - self.v) * h * 2.2
        side = (H.T @ (vel - self.v))[1] * 0.0022 + (yaw - self.yaw0) * -2.0
        self.yaw0 += (yaw - self.yaw0) * h * 3.0
        acc = 60 * (side - self.angle) - 7 * self.rate
        self.rate += acc * h
        self.angle += self.rate * h


def planted_slide(o, perf, previous):
    """Distance moved by sucker points that are meant to be holding still."""
    stance = np.array([[q == 'stance'] for q in perf.state])
    planted = (perf.aw > 0.98) & stance & (np.abs(o.s - (perf.sf + 26)[:, None]) < 30)
    return np.linalg.norm(o.x - previous, axis=-1)[planted]


def report(clip, o, rec, fps, slides):
    """Print the numbers that show whether the motion is sound."""
    x = rec['x']
    n = len(x)
    speed = np.linalg.norm(np.diff(x, axis=0) * fps, axis=-1)
    acc = np.linalg.norm(np.diff(x, 2, axis=0), axis=-1) * fps ** 2
    touching = (x[..., 2] < ground(x[..., 0], x[..., 1]) + o.rad * 1.25)
    print(clip, 'frames', n, 'finite', np.isfinite(x).all(), 'max node speed mm/s', speed.max().round(),
          'median', np.median(speed).round(1), 'p99.9 accel', np.percentile(acc, 99.9).round())
    link = np.linalg.norm(np.diff(x, axis=2), axis=-1)
    print(' segment stretch min/max', (link / o.l).min().round(2), (link / o.l).max().round(2),
          ' arms touching (mean)', touching[:, :, 25:50].any(2).sum(1).mean().round(1))
    head = rec['p']
    peak = float(np.linalg.norm(np.diff(head, axis=0), axis=1).max() * fps / 10)
    print(' head travel mm', np.round(head[-1] - head[0]), ' peak speed cm/s', round(peak, 1))
    if slides:
        slide = np.concatenate(slides) * fps
        print(' planted feet slide mm/s: median', np.median(slide).round(2),
              'p95', np.percentile(slide, 95).round(2))
        print(' mean tip speed per arm mm/s', speed[:, :, 60:].mean((0, 2)).round())


def run(clip, out, fps=24, sub=3):
    """Simulate one performance and write the motion to an .npz file."""
    o = ArmSolver(h=1 / (fps * sub))
    perf = REG[clip](o)
    H, p = perf.head(0.0, 0.0)
    o.settle_pose(H, p)
    warm_up(o, perf, H, p)

    rec = {k: [] for k in RECORDED}
    sway = MantleSway(p)
    slides = []
    previous = None
    t = 0.0
    for _ in range(int(perf.dur * fps)):
        for _ in range(sub):
            H, p = perf.head(t, o.h)
            o.step(H, p, perf.control(t, H, p), iters=9)
            t += o.h
            sway.update(H, p, o.h, perf.title == 'crawl')
        if hasattr(perf, 'aw'):
            if previous is not None:
                slides.append(planted_slide(o, perf, previous))
            previous = o.x.copy()
        info = perf.info
        for k in OPTIONAL:
            if k in info:
                rec.setdefault(k, []).append(float(info[k]))
        now = dict(x=o.x, U=o.U, V=o.V, lam=o.lam, H=H, p=p, breath=info['breath'], amp=info['amp'],
                   jet=info['jet'], beta=info['beta'], gamma=sway.angle, billow=info['billow'],
                   contact=o.contact)
        for k, v in now.items():
            rec[k].append(np.array(v, float).copy())

    rec = {k: np.stack(v) for k, v in rec.items()}
    for k in ('x', 'U', 'V', 'lam'):
        rec[k] = lowpass(rec[k], 0.8)
    for k in ('U', 'V'):
        rec[k] /= np.linalg.norm(rec[k], axis=-1, keepdims=True)
    report(clip, o, rec, fps, slides)
    if _rocks is not None:
        rec['rocks'] = _rocks
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, s=o.s, R=o.R, fps=fps, **{k: v.astype(np.float32) for k, v in rec.items()})


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in REG:
        sys.exit('usage: python sim.py <crawl|jet> <out.npz> [fps]')
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
