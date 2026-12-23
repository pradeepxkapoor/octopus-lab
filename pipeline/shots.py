"""The six shots of the 30-second film, one performance per shot, built on sim.py.

    python pipeline/shots.py <shot[,shot]|all> <geo.npz> <workdir>

For each shot this simulates the motion (<workdir>/<shot>.npz), wraps the skin
around it with bake.py, and writes <workdir>/<shot>/ with

    skin.pc2, suck.pc2      point caches for Blender
    sand.pc2                flying grains (jetexit only)
    anim.npz                eyes, head path and colour timing

Shots in film order: eye, colour, reach, top, umbrella, jetexit.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake  # noqa: E402
import sim  # noqa: E402
from geo import S_BASE, S_END, sstep  # noqa: E402
from sim import TAU, Crawl, Jet, Noise, bell, ground, rot, win  # noqa: E402

NEVER = (99, 100, 101)          # reach times beyond the end of any shot: no reach
# x, y, half length, half width, turn, height, seed
ROCK = np.array([[372.0, 74.0, 262.0, 158.0, 0.20, 50.0, 3.0]])


class Rest(Crawl):
    """Sitting still but alive: breathing and small arm movements."""
    title = 'crawl'

    def __init__(self, o, seed=11):
        super().__init__(o, seed)
        self.rt = NEVER
        self.tnext[:] = 99

    def speed(self, t):
        return 0.0


class Eye(Rest):
    """A blink, then the head tips forward while eye and pupil stay level."""
    dur = 4.0

    def head(self, t, dt):
        H, p = super().head(t, dt)
        pitch = -0.13 * bell(0.2, 1.3, t) + 0.47 * bell(1.75, 3.05, t)
        roll = 0.05 * bell(1.9, 3.2, t)
        shift = np.array([-10 * bell(1.75, 3.05, t), 0, 3 * bell(1.8, 3.0, t)])
        return H @ rot([0, 1, 0], pitch) @ rot([1, 0, 0], roll), p + shift

    def control(self, t, H, p):
        c = super().control(t, H, p)
        blink = 0.97 * bell(0.75, 0.93, t) * (1 - bell(0.99, 1.42, t)) + 0.16 * bell(2.2, 2.8, t)
        self.info.update(amp=1.5, blink=blink, front=0.0, spike=0.0)
        return c


class Colour(Rest):
    """Pale and smooth, then a red wave runs out from the eyes and the skin rises into spikes."""
    dur = 5.0

    def __init__(self, o, seed=11):
        super().__init__(o, seed)
        self.act[:] = 0.5

    def head(self, t, dt):
        H, p = super().head(t, dt)
        up = bell(1.05, 1.75, t)
        lift = np.array([0, 0, 17 * up - 6 * win(0.6, 1.0, 1.05, 1.4, t)])
        return H @ rot([0, 1, 0], -0.10 * up), p + lift

    def control(self, t, H, p):
        c = super().control(t, H, p)
        o = self.o
        up = bell(1.0, 1.7, t)
        c['curl'] = c['curl'] + up * 0.55 * sstep(0.55, 0.95, o.xi) / o.R * 0.30    # tips curl as it tenses
        self.info.update(front=float(np.clip((t - 1.0) / 1.55, 0, 1)),              # colour wave
                         spike=float(np.clip((t - 1.35) / 1.75, 0, 1)),             # skin relief, 0.35 s later
                         blink=0.0, amp=1.0 + 0.5 * up)
        return c


class Reach(Rest):
    """One arm, coiled with its suckers outward, unrolls over the rock towards the lens."""
    dur = 5.0

    def __init__(self, o, seed=11):
        super().__init__(o, seed)
        self.a = 0                  # the reaching arm
        self.az[7] = -0.95          # its neighbours make room
        self.az[1] = 1.32

    def head(self, t, dt):
        H, p = super().head(t, dt)
        H = H @ rot([0, 1, 0], 0.09 * bell(0.5, 2.2, t)) @ rot([0, 0, 1], 0.10)
        return H, p + np.array([14 * bell(0.6, 2.6, t), 0, 8])

    def path(self, root):
        """The line the arm lies down on: over the sand, then over the rock."""
        h = np.linspace(0, 860, 260)
        az = 0.215
        x = root[0] + h * math.cos(az)
        y = root[1] + h * math.sin(az)
        clearance = np.interp(S_BASE + h, self.o.s[self.a], self.o.rad[self.a])
        g = ground(x, y) + clearance
        z = root[2] + (g - root[2]) * sstep(0, 95, h)
        k = np.hanning(15)
        k /= k.sum()
        for _ in range(3):
            z = np.maximum(np.convolve(np.pad(z, 7, 'edge'), k, 'valid'), g * (h > 60) + z * (h <= 60))
        z[0] = root[2]
        P = np.stack([x, y, z], 1)
        return P, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])

    def control(self, t, H, p):
        c = super().control(t, H, p)
        o = self.o
        a = self.a
        s, xi = o.s[a], o.xi[a]
        mh = o.m[a] / o.h ** 2
        inv = 1 / o.R[a]
        tip = sstep(0.6, 0.92, xi)

        # the bend moves out along the arm; everything behind it lies on the path
        u = 0.55 * float(np.clip((t - 0.55) / 3.35, 0, 1)) + 0.45 * bell(0.45, 3.95, t)
        bend_at = 0.33 + 0.80 * u
        behind = sstep(0.035, -0.035, xi - bend_at)
        stretch = 1 + 0.13 * behind * sstep(40, 100, s)
        P, S = self.path(p + S_BASE * (o.d0[a] @ H.T))
        Ls = np.concatenate([[0], np.cumsum(o.l[a, 3:] * 0.5 * (stretch[3:-1] + stretch[4:]))])
        on_path = np.stack([np.interp(Ls, S, P[:, k]) for k in range(3)], 1)
        wander = bell(3.35, 4.2, t)                             # at the end the tip explores
        free = 1 - wander * sstep(0.62, 0.84, xi)
        pull = np.zeros(o.N)
        target = o.x[a].copy()
        target[3:] = on_path
        pull[3:] = (behind[3:] * sstep(40, 85, s[3:]) * mh[3:]
                    * (0.35 + 1.1 * sstep(0.0, 0.16, bend_at - xi[3:])) * free[3:])

        # ahead of the bend the arm is still coiled
        coil = 5.7 / (S_END[a] - s + 7.0) * sstep(-0.012, 0.045, xi - bend_at)
        c['curl'][a] = coil + wander * tip * inv * (0.20 + 0.20 * np.sin(TAU * (0.62 * t - 1.25 * xi)))
        c['sway'][a] = (wander * tip * inv * 0.22 * np.sin(TAU * (0.41 * t - 0.8 * xi) + 1.0)
                        + 0.02 * inv * sstep(0, .1, xi - bend_at) * math.sin(2.1 * t))
        c['pull'][a] = pull
        c['target'][a] = target
        c['stretch'][a] = stretch
        c['roll'][a] = 0
        c['roll_hold'][a] = 7.0 * behind
        self.aw[a] = 0

        # the coil is stiff and nearly weightless until it lands
        hold = sstep(-0.05, 0.03, xi - bend_at) * (1 - wander)
        stiff = np.ones((8, o.N))
        stiff[a] += 13 * hold + 2.0 * wander * tip
        c['stiff'] = stiff
        gravity = np.full((8, o.N), 420.0)
        gravity[a] = 420 - 400 * np.maximum(hold, 0.75 * wander * tip)
        c['gravity'] = gravity
        self.info.update(blink=0.0)
        return c


class Top(Crawl):
    """A brisker crawl, filmed from straight above."""
    dur = 12.6

    def __init__(self, o, seed=11):
        super().__init__(o, seed)
        self.rt = NEVER

    def speed(self, t):
        v = 76.0 * bell(4.0, 5.4, t)
        return v * (0.72 + 0.28 * math.sin(TAU * 0.41 * t + 0.6) * math.sin(TAU * 0.17 * t + 1.0)
                    + 0.18 * math.sin(TAU * 0.73 * t))


class Umbrella:
    """Pushes off with closed arms, then the web opens like an umbrella and it hangs in the light."""
    dur = 5.0
    title = 'umbrella'

    def __init__(self, o, seed=5):
        self.o = o
        r = np.random.default_rng(seed)
        self.curl_noise = Noise(r, 5, 1.2, (0.10, 0.32))
        self.sway_noise = Noise(r, 5, 1.2, (0.10, 0.32))
        self.pt = r.uniform(0, 50, 8)
        self.breath_ph = 0.2
        self.P = np.zeros(3)

    def head(self, t, dt):
        z = (ground(0, 0) + 43 + 110 + 400 * bell(-0.60, 2.20, t) - 30 * bell(3.0, 5.4, t)
             + 4 * math.sin(TAU * 0.3 * t))
        self.P = np.array([-46 * bell(0.2, 4.0, t), 12 * math.sin(0.8 * t), z])
        tilt = -0.36 * bell(0.5, 2.5, t)
        yaw = 0.05 + 0.30 * bell(0.3, 4.9, t)
        roll = 0.05 * math.sin(TAU * 0.22 * t)
        return rot([0, 0, 1], yaw) @ rot([0, 1, 0], tilt) @ rot([1, 0, 0], roll), self.P.copy()

    def control(self, t, H, p):
        o = self.o
        s, xi, N = o.s, o.xi, o.N
        self.pt += o.h
        inv = 1 / o.R
        dist = sstep(0.3, 0.7, xi)
        tip = sstep(0.55, 0.95, xi)
        opened = bell(0.40, 1.75, t)
        overshoot = win(1.6, 2.1, 2.3, 3.2, t)
        floating = bell(0.0, 0.6, t)

        def share(w):
            """Scale a profile so it sums to 1 along each arm."""
            return w / (w[:, 1:] * o.l).sum(1, keepdims=True)

        crown = share(np.exp(-((s - 70) / 26.0) ** 2))
        rib = share(sstep(170, 330, s) * (1 - sstep(0.66, 0.95, xi)))
        end = share(tip * (0.35 + xi ** 3))
        curl = (-crown * (math.radians(58) * (1 - opened) - math.radians(15 + 8 * overshoot) * opened)
                - rib * math.radians(14 * (1 - opened) * floating + 50 * opened - 14 * overshoot)
                + end * (2.6 * opened + 1.4 * (1 - opened)))
        curl += 0.055 * inv * dist * self.curl_noise(xi, self.pt)
        sway = 0.05 * inv * dist * self.sway_noise(xi, self.pt)
        stretch = 1 + 0.09 * opened * sstep(40, 120, s) * (1 - tip)
        self.breath_ph += o.h * 0.35
        self.info = dict(breath=self.breath_ph, amp=0.7, jet=0.55 * win(0.0, 0.3, 0.4, 1.1, t),
                         beta=math.radians(24) * bell(0.3, 2.0, t),
                         billow=0.75 * opened * bell(1.4, 2.4, t) + 0.3 * overshoot, blink=0.0)
        return dict(stretch=stretch, curl=curl, sway=sway, roll=np.zeros((8, N)), roll_hold=np.zeros((8, N)),
                    pull=np.zeros((8, N)), target=np.zeros((8, N, 3)), beta=self.info['beta'],
                    gravity=420 - 390 * floating, dragk=0.30 + 0.35 * bell(2.4, 3.6, t),
                    shoulder=1 + 7.0 * opened, shc=190, shw=190, fric=0.05)


class JetExit(Jet):
    """Gathers, blasts off and leaves the frame."""
    dur = 7.0

    def __init__(self, o, seed=5):
        super().__init__(o, seed)
        self.pulses = [1.25, 2.10, 3.00, 3.95]
        self.land = 99.0            # never lands
        self.thrust = 4700.0

    def control(self, t, H, p):
        c = super().control(t, H, p)
        self.info['blink'] = 0.0
        return c


def sand(out, n=42000, frames=168, fps=24, t0=1.27, seed=2):
    """Grains blown off the seabed by the launch: drag, swirl and slow settling.

    The order of the random calls below decides the result, so keep it.
    """
    r = np.random.default_rng(seed)
    wake = r.random(n) < 0.24                           # grains dragged along behind the animal
    ang = r.uniform(0, TAU, n)
    rad = 330 * np.sqrt(r.random(n))
    x = np.stack([rad * np.cos(ang) + 40, rad * np.sin(ang), np.zeros(n)], 1)
    x[wake, 0] = r.uniform(-420, 120, wake.sum())
    x[wake, 1] *= 0.45
    start = (t0 + 0.30 * r.random(n) ** 2
             + np.where(wake, np.clip(-x[:, 0] / 900, 0, 0.5) + 0.12, 0) + rad / 1900)
    e = r.random(n)
    v = np.stack([np.cos(ang) * 420 * e + 260 * r.random(n), np.sin(ang) * 420 * e,
                  110 + 1150 * r.random(n) ** 1.6], 1)
    v[wake] = np.stack([-r.uniform(250, 900, wake.sum()), r.normal(0, 90, wake.sum()),
                        r.uniform(200, 900, wake.sum())], 1)
    tau = r.uniform(0.16, 0.42, n)[:, None]             # how quickly the water stops a grain
    fall = (2 + 30 * r.random(n) ** 2.4)
    x[:, 2] = ground(x[:, 0], x[:, 1]) - 12             # hidden under the sand until it starts
    k = r.normal(0, 1, (6, 3)) / 210                    # six swirl waves
    ph = r.uniform(0, TAU, (6, 3))
    amp = r.normal(0, 1, (6, 3))
    size = 0.45 + 0.95 * r.random(n) ** 3
    triangle = np.array([[1, 0, 0], [-0.5, 0.87, 0], [-0.5, -0.87, 0]]) * 1.0
    Q = np.linalg.qr(r.normal(0, 1, (n, 3, 3)))[0]
    shape = np.einsum('ij,njk->nik', triangle, Q) * size[:, None, None]

    f = bake.pc2(os.path.join(out, 'sand.pc2'), n * 3, frames)
    first = None
    sub = 4
    h = 1 / fps / sub
    for i in range(frames):
        for j in range(sub):
            t = (i + j / sub) / fps
            on = t > start
            arg = x @ k.T
            swirl = sum(np.cross(k[m] * 210, amp[m])[None] * np.cos(arg[:, m] + ph[m, 0] + 0.5 * t)[:, None]
                        for m in range(6)) * 17.0 * math.exp(-max(0, t - 2.5) / 5)
            wanted = swirl - np.stack([0 * fall, 0 * fall, fall], 1)
            v[on] += ((wanted - v) / tau)[on] * h
            x[on] += v[on] * h
            g = ground(x[:, 0], x[:, 1]) + 0.3
            hit = on & (x[:, 2] < g) & (v[:, 2] < 0)
            x[hit, 2] = g[hit]
            v[hit] = 0
        w = ((x[:, None] + shape) * 0.001).astype('<f4').reshape(-1, 3)
        w.tofile(f)
        if first is None:
            first = w.copy()
    f.close()
    np.save(os.path.join(out, 'sand_first.npy'), first)


# shot -> (performance, rocks, range of simulated frames to keep)
SHOTS = dict(eye=(Eye, None, None),
             colour=(Colour, None, None),
             reach=(Reach, ROCK, None),
             top=(Top, None, (204, 300)),
             umbrella=(Umbrella, None, None),
             jetexit=(JetExit, None, None))
# frames per shot in the finished film, in film order
FRAMES = dict(eye=96, colour=120, reach=120, top=96, umbrella=120, jetexit=168)


def make(name, geo, work):
    """Simulate and bake one shot."""
    performance, rocks, cut = SHOTS[name]
    sim.set_rocks(rocks)
    sim.REG[name] = performance
    out = os.path.join(work, name)
    os.makedirs(out, exist_ok=True)
    motion = os.path.join(work, name + '.npz')
    sim.run(name, motion)
    bake.main(geo, motion, out, None if cut is None else list(range(*cut)))
    if name == 'jetexit':
        sand(out)


def main():
    if len(sys.argv) != 4:
        sys.exit('usage: python shots.py <shot[,shot]|all> <geo.npz> <workdir>')
    names = list(SHOTS) if sys.argv[1] == 'all' else sys.argv[1].split(',')
    unknown = [n for n in names if n not in SHOTS]
    if unknown:
        sys.exit(f"unknown shot {', '.join(unknown)}. Choose from: {', '.join(SHOTS)}")
    for n in names:
        make(n, sys.argv[2], sys.argv[3])


if __name__ == '__main__':
    main()
