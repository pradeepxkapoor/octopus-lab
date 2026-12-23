"""Build the octopus at rest: skin mesh, binding to the arms, and the sucker table.

    python pipeline/geo.py build/geo.npz

Units are millimetres. Only numpy is needed.

Rest frame: +X is the front (between arms L1 and R1), +Y is left, +Z is up.
The eight arms lie straight in the plane z = 0.

How it works
------------
1. The body is a signed distance function (SDF): simple shapes joined with
   soft minimums, so one part flows into the next.
2. "Surface nets" turn the zero level of that function into a quad mesh.
3. Past ``TUBE_START`` each arm continues as a regular tube of rings, stitched
   to the body.
4. Every vertex gets a binding (which two arms it follows, and where) and a few
   masks that the materials use.

Arrays in geo.npz
-----------------
V, Q, T         vertices, quads, triangles
k0, k1          the two arms on either side of a vertex
s0, u0 / s1, u1 distance along, and across, arm k0 / k1
w1              weight of arm k1 (arm k0 gets 1 - w1)
A               1 = moves with the arms, 0 = moves with the head
mantle, armish, dorsal, eye, lid, inner, siph, along, web, pk    skin masks
suck            one row per sucker: arm, s, u, height, row side, twist,
                diameter, random seed
arm_len, s_end, phi    arm lengths, end positions and azimuths
"""
import math
import os
import sys

import numpy as np

# ---------------------------------------------------------------- proportions
MANTLE_LENGTH = 160.0
# Arm order everywhere: L1 L2 L3 L4 R4 R3 R2 R1. Azimuth is measured from +X.
ARM_NAMES = ['L1', 'L2', 'L3', 'L4', 'R4', 'R3', 'R2', 'R1']
ARM_PHI = np.radians([22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5])
ARM_LEN = MANTLE_LENGTH * 4.0 * np.array([0.92, 1.06, 1.02, 0.97, 0.99, 1.00, 1.08, 0.90])
S_BASE = 38.0                   # the arm proper starts here (distance from the axis)
S_END = S_BASE + ARM_LEN
TUBE_START = 246.0              # the body mesh hands over to the arm tubes here
TUBE_SIDES = 32                 # vertices around one arm
# Web depth per sector (between arm k and k+1): L1-R1 is the shallowest.
WEB_DEPTH = 205.0 * np.array([0.93, 1.02, 1.04, 0.92, 1.04, 1.02, 0.93, 0.82])
SECTOR = np.radians(45.0)


# ---------------------------------------------------------------- small maths
def sstep(a, b, x):
    """Smoothstep: 0 at a, 1 at b, eased in between (a may be larger than b)."""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def arm_R(s, k):
    """Half width of arm k at distance s from the body axis."""
    x = np.clip((s - S_BASE) / ARM_LEN[k], 0, 1)
    return 23.0 * (1 - x) ** 0.88 * (1 - 0.10 * np.sin(np.pi * np.clip(x * 1.3, 0, 1))) + 0.75


def nrm(v):
    """Unit vector."""
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def nearest_arm(phi):
    """Index of the arm closest to each azimuth."""
    return np.mod(np.round((phi - ARM_PHI[0]) / SECTOR).astype(int), 8)


def arm_direction(k):
    """Unit vectors along the resting arms k (an integer array)."""
    return np.stack([np.cos(ARM_PHI[k]), np.sin(ARM_PHI[k]), 0 * k], 1)


# ---------------------------------------------------------------- landmarks
NECK = np.array([-34.0, 0, 70.0])
MAX = nrm([-0.94, 0, 0.34])                 # mantle axis, from the neck to the apex
MC = np.array([-104.0, 0, 95.0])            # mantle centre
MZ = nrm(np.cross(MAX, [0, 1, 0])) * 1.0    # mantle "up"
if MZ[2] < 0:
    MZ = -MZ
EYE_C = np.array([5.0, 35.6, 87.0])         # left eyeball centre; mirror y for the right
EYE_R = 13.2
EYE_N = nrm([0.30, 1.0, 0.16])              # where the left eye looks
SIPH_A = np.array([-46.0, 26.0, 44.0])      # the siphon runs A -> B -> C
SIPH_B = np.array([-26.0, 50.0, 37.0])
SIPH_C = np.array([-6.0, 62.0, 38.0])


def eye_axes(side):
    """Outward, horizontal and vertical axes of the eye (side is 1 left, -1 right)."""
    outward = EYE_N.copy()
    outward[1] *= side
    up = np.array([0, 0, 1.0])
    up = nrm(up - outward * (up @ outward))
    horizontal = np.cross(up, outward)
    return outward, horizontal, up


# ---------------------------------------------------------------- distance functions
def smin(a, b, k):
    """Soft minimum: joins two shapes with a fillet of about k mm."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    """Soft maximum: cuts one shape with another, with a rounded edge."""
    return -smin(-a, -b, k)


def ell(p, c, r):
    """Approximate distance to an ellipsoid with centre c and radii r."""
    q = p - np.asarray(c, p.dtype)
    r = np.asarray(r, p.dtype)
    k0 = np.sqrt(((q / r) ** 2).sum(-1)) + 1e-6
    k1 = np.sqrt(((q / (r * r)) ** 2).sum(-1)) + 1e-9
    return k0 * (k0 - 1) / k1


def cone(p, a, b, ra, rb):
    """Distance to a round cone from a (radius ra) to b (radius rb)."""
    a = np.asarray(a, p.dtype)
    b = np.asarray(b, p.dtype)
    ab = b - a
    h = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    d = p - a - h[..., None] * ab
    return np.sqrt((d * d).sum(-1)) - (ra + (rb - ra) * h)


def sdf_arm(p, k):
    """One arm: a tapering, slightly flattened superellipse along its azimuth."""
    c, sn = math.cos(ARM_PHI[k]), math.sin(ARM_PHI[k])
    s = p[..., 0] * c + p[..., 1] * sn
    u = -p[..., 0] * sn + p[..., 1] * c
    v = p[..., 2]
    half_width = arm_R(s, k)
    half_height = np.where(v > 0, 0.86 * half_width, 0.74 * half_width)
    n = np.where(v > 0, 2.15, 2.8)
    q = (np.abs(u / half_width) ** n + np.abs(v / half_height) ** n) ** (1 / n)
    d = (q - 1) * half_height
    return np.where(s < 0, np.maximum(d, -s), d)


def sdf_web(p):
    """The thin membrane between neighbouring arms, with a scalloped edge."""
    rho = np.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2) + 1e-6
    phi = np.arctan2(p[..., 1], p[..., 0])
    g = np.mod(phi - ARM_PHI[0], 2 * np.pi) / SECTOR
    k = np.clip(np.floor(g).astype(int), 0, 7)
    f = g - k
    e = np.abs(2 * f - 1)                                       # 1 at the arms, 0 half way
    edge = WEB_DEPTH[k] * (0.60 + 0.50 * e ** 2.4)
    thickness = 3.0 - 1.5 * np.clip(rho / edge, 0, 1) ** 2
    lift = 2.0 + 3.5 * (1 - e ** 2) * np.clip(rho / 120, 0, 1)  # the membrane billows slightly
    return smax(np.abs(p[..., 2] - lift) - thickness, (rho - edge) * 0.85, 3.0)


def sdf_neck(p):
    return cone(p, (-14, 0, 64), (-52, 0, 78), 31.0, 34.0)


def sdf_head(p, neck):
    """Crown, head column, brow, the two eye mounds and the neck."""
    head = cone(p, (0, 0, 2), (-6, 0, 68), 54.0, 32.0)
    face = cone(p, (46, 0, 2), (4, 0, 70), 25.0, 27.0)
    head = smin(head, face, 16.0)
    brow = ell(p, (0, 0, 84), (27, 33, 17))
    head = smin(head, brow, 12.0)
    for side in (1, -1):
        c = np.array([3.5, 32.0 * side, 86.5])
        head = smin(head, ell(p, c, (23.0, 21.5, 20.5)), 9.0)
    return smin(head, neck, 12.0)


def mantle_frame(p):
    """Coordinates along the mantle axis (a), across it (y) and upwards (w)."""
    q = p - MC.astype(p.dtype)
    a = q @ MAX.astype(p.dtype)
    w = q @ MZ.astype(p.dtype)
    return a, q[..., 1], w


def mantle_collar(a, y, w):
    """The free edge of the mantle: a sleeve round the neck, open at the sides and below."""
    r = np.sqrt((y / 1.10) ** 2 + (w + 5.0) ** 2) + 1e-6
    around = np.arctan2(np.abs(y), w + 5.0)             # 0 on top .. pi underneath
    opening = sstep(0.85, 1.55, around)
    radius = 44.0 + 5.0 * opening * sstep(-48, -72, a)  # flares towards the lip
    return r, around, opening, radius


def cavity_from(a, r, opening, radius, neck):
    gap = 5.5 * opening - 6.0 * (1 - opening)
    cavity = smax(smax(r - (radius - 2.2), a + 26.0, 8.0), gap - neck, 4.0)
    return cavity + (1 - opening) * 12.0


def sdf_mantle_cavity(p):
    """Distance to the open space between the neck and the mantle collar."""
    neck = sdf_neck(p)
    a, y, w = mantle_frame(p)
    r, _, opening, radius = mantle_collar(a, y, w)
    return cavity_from(a, r, opening, radius, neck)


def sdf_mantle(p, neck):
    """The mantle bag with its collar. Returns (mantle, cavity, axial coordinate)."""
    a, y, w = mantle_frame(p)
    t = np.clip(a / 80.0, -1.3, 1.3)
    fat = 1.0 + 0.13 * t - 0.10 * t * t
    shaped = np.stack([a, y / fat, np.where(w < 0, w / (1.10 * fat), w / fat)], -1)
    mantle = ell(shaped, (0, 0, 0), (81.0, 56.0, 50.0))
    mantle += 2.2 * np.exp(-(y / 9.0) ** 2) * sstep(-30, 40, a) * (w > 0)   # faint dorsal furrow

    r, around, opening, radius = mantle_collar(a, y, w)
    lip = -40.0 - 33.0 * opening + 7.0 * sstep(2.3, 3.0, around)
    sleeve = smax(smax(r - (radius + 2.6), lip - a, 4.0), a + 18.0, 6.0)
    mantle = smin(mantle, sleeve, 7.0)
    cavity = cavity_from(a, r, opening, radius, neck)
    return smax(mantle, -cavity, 2.6), cavity, a


def add_siphon(d, p):
    """One hollow tube that leaves on the left side."""
    tube = smin(cone(p, SIPH_A, SIPH_B, 13.5, 10.6), cone(p, SIPH_B, SIPH_C, 10.6, 8.8), 6.0)
    d = smin(d, tube, 7.0)
    bore = smin(cone(p, SIPH_A + (SIPH_B - SIPH_A) * 0.4, SIPH_B, 4.0, 5.0),
                cone(p, SIPH_B, SIPH_C + (SIPH_C - SIPH_B) * 0.6, 5.0, 6.4), 2.0)
    return smax(d, -bore, 2.6)


def carve_eyes(d, p):
    """Eyelids: a lens-shaped slit over the ball, soft folds, and the socket."""
    for side in (1, -1):
        outward, horizontal, up = eye_axes(side)
        q = p - (EYE_C * np.array([1, side, 1])).astype(p.dtype)
        x = q @ horizontal.astype(p.dtype)
        z = q @ up.astype(p.dtype)
        o = q @ outward.astype(p.dtype)
        arched = z - 1.0 + 0.012 * x * x                        # arched upper lid
        slit = (np.sqrt((x / 11.0) ** 2 + (arched / 5.2) ** 2) - 1) * 5.2
        ring = (np.sqrt((x / 15.5) ** 2 + (arched / 9.5) ** 2) - 1) * 9.5
        fold = 0.7 * np.exp(-(ring / 2.0) ** 2) * (o > 0)
        d = d + fold
        d = np.where(o > 0, smax(d, -slit, 2.4), d)
        ball = np.sqrt((q ** 2).sum(-1)) - (EYE_R + 0.2)
        d = smax(d, -ball, 0.8)
    return d


def add_mouth(d, p):
    """A closed oral disc, a round puckered lip, a throat and the tip of the beak."""
    r = np.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2)
    z = p[..., 2]
    angle = np.arctan2(p[..., 1], p[..., 0])
    pucker = 0.7 * np.cos(9 * angle) + 0.4 * np.cos(14 * angle + 1.0)
    lip = np.sqrt((r - 10.2) ** 2 + (z + 21.5) ** 2) - (4.2 + pucker * sstep(4, 10, r))
    d = smin(d, lip, 7.0)
    d = smax(d, -ell(p, (0, 0, -26), (6.6, 6.6, 13)), 3.0)
    return smin(d, ell(p, (0, 0, -16), (4.6, 3.4, 6.0)), 0.8)


def sdf_body(p):
    """The whole animal. Negative inside, positive outside."""
    neck = sdf_neck(p)
    head = sdf_head(p, neck)
    mantle, cavity, a = sdf_mantle(p, neck)
    head = smax(head, -smax(cavity, -(a + 60.0), 6.0), 9.0)
    d = smin(head, mantle, 6.0)
    arms = None
    for k in range(8):
        arm = sdf_arm(p, k)
        arms = arm if arms is None else smin(arms, arm, 7.0)
    d = smax(d, -(p[..., 2] + 3.0), 8.0)    # underneath, the arms themselves run in to the mouth
    d = smin(d, arms, 26.0)
    d = smin(d, sdf_web(p), 9.0)
    d = add_siphon(d, p)
    d = carve_eyes(d, p)
    return add_mouth(d, p)


def evaluate(p, chunk=400000):
    """sdf_body for a long list of points, in chunks to limit memory."""
    out = np.empty(len(p), np.float32)
    for i in range(0, len(p), chunk):
        out[i:i + chunk] = sdf_body(p[i:i + chunk].astype(np.float32))
    return out


def gradient(p, e=0.35):
    """Central-difference gradient of the body distance."""
    g = np.empty_like(p)
    for axis_ in range(3):
        d = np.zeros(3, p.dtype)
        d[axis_] = e
        g[:, axis_] = (evaluate(p + d) - evaluate(p - d)) / (2 * e)
    return g


# ---------------------------------------------------------------- surface nets
def grid_axis(lo, a, b, hi, fine, coarse):
    """Sample positions: fine between a and b, gradually coarser outside."""
    out = [lo]
    while out[-1] < hi:
        x = out[-1]
        d = max(a - x, x - b, 0)
        out.append(x + min(coarse, fine + d * 0.05))
    return np.array(out, np.float32)


def surface_nets(field):
    """Quad mesh of the zero level of a 3D array, in grid-index coordinates."""
    nx, ny, nz = field.shape
    cells = (nx - 1, ny - 1, nz - 1)
    inside = field < 0
    position_sum = np.zeros(cells + (3,), np.float32)
    count = np.zeros(cells, np.uint8)
    ids = -np.ones(cells, np.int64)
    crossings = {}
    # Each cell vertex is the mean of the crossings on the cell's edges.
    for axis_ in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis_] = slice(0, -1)
        b[axis_] = slice(1, None)
        fa, fb = field[tuple(a)], field[tuple(b)]
        changes = inside[tuple(a)] != inside[tuple(b)]
        where = np.argwhere(changes)
        t = (fa[changes] / (fa[changes] - fb[changes])).astype(np.float32)
        pos = where.astype(np.float32)
        pos[:, axis_] += t
        o1, o2 = [x for x in range(3) if x != axis_]
        for d1 in (0, 1):
            for d2 in (0, 1):
                cell = where.copy()
                cell[:, o1] -= d1
                cell[:, o2] -= d2
                ok = ((cell[:, o1] >= 0) & (cell[:, o2] >= 0)
                      & (cell[:, o1] < cells[o1]) & (cell[:, o2] < cells[o2]))
                np.add.at(position_sum, tuple(cell[ok].T), pos[ok])
                np.add.at(count, tuple(cell[ok].T), 1)
        crossings[axis_] = (where, inside[tuple(a)][changes])
    active = count > 0
    ids[active] = np.arange(int(active.sum()))
    vertices = position_sum[active] / count[active][:, None]

    # One quad for every grid edge that crosses the surface.
    quads = []
    for axis_ in range(3):
        where, starts_inside = crossings[axis_]
        o1, o2 = [(1, 2), (2, 0), (0, 1)][axis_]
        ok = ((where[:, o1] > 0) & (where[:, o2] > 0)
              & (where[:, o1] < cells[o1]) & (where[:, o2] < cells[o2]))
        where = where[ok]
        starts_inside = starts_inside[ok]

        def corner(d1, d2):
            cell = where.copy()
            cell[:, o1] -= d1
            cell[:, o2] -= d2
            return ids[tuple(cell.T)]

        q = np.stack([corner(1, 1), corner(0, 1), corner(0, 0), corner(1, 0)], 1)
        q[~starts_inside] = q[~starts_inside][:, ::-1]
        quads.append(q)
    return vertices, np.concatenate(quads)


def polygonise_body():
    """Sample the distance function on a graded grid and extract the surface."""
    extent = TUBE_START + 14
    X = grid_axis(-extent, -62, 46, extent, 1.35, 3.6)
    Y = grid_axis(-extent, -64, 64, extent, 1.35, 3.6)
    Z = grid_axis(-40, -24, 116, 170, 1.45, 3.0)
    print('grid', len(X), len(Y), len(Z))
    field = np.empty((len(X), len(Y), len(Z)), np.float32)
    YY, ZZ = np.meshgrid(Y, Z, indexing='ij')
    for i in range(0, len(X), 6):
        xs = X[i:i + 6]
        g = np.empty((len(xs),) + YY.shape + (3,), np.float32)
        g[..., 0] = xs[:, None, None]
        g[..., 1] = YY
        g[..., 2] = ZZ
        field[i:i + 6] = sdf_body(g)
    V, Q = surface_nets(field)
    del field
    P = np.stack([np.interp(V[:, 0], np.arange(len(X)), X),
                  np.interp(V[:, 1], np.arange(len(Y)), Y),
                  np.interp(V[:, 2], np.arange(len(Z)), Z)], 1).astype(np.float32)
    print('nets', P.shape, Q.shape)
    return P, Q


# ---------------------------------------------------------------- mesh clean-up
def edges_of(Q):
    """Unique undirected edges of a quad list."""
    E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    E = np.sort(E, 1)
    E = E[E[:, 0] != E[:, 1]]
    return np.unique(E, axis=0)


def neighbours_mean(V, E, degree):
    m = np.zeros_like(V)
    np.add.at(m, E[:, 0], V[E[:, 1]])
    np.add.at(m, E[:, 1], V[E[:, 0]])
    return m / degree[:, None]


def cut_arms(P, Q):
    """Drop everything past the plane where the arm tubes take over."""
    rho = np.hypot(P[:, 0], P[:, 1])
    phi = np.arctan2(P[:, 1], P[:, 0])
    s = rho * np.cos(phi - ARM_PHI[nearest_arm(phi)])
    past = (s > TUBE_START)
    return Q[~past[Q].any(1)]


def keep_biggest_piece(P, Q):
    """Keep the largest connected piece and renumber its vertices."""
    E = edges_of(Q)
    label = np.arange(len(P))
    while True:
        l2 = label.copy()
        np.minimum.at(l2, E[:, 0], label[E[:, 1]])
        np.minimum.at(l2, E[:, 1], label[E[:, 0]])
        l2 = l2[l2]
        if (l2 == label).all():
            break
        label = l2
    used = np.unique(Q)
    values, counts = np.unique(label[used], return_counts=True)
    keep = label == values[counts.argmax()]
    Q = Q[keep[Q].all(1)]
    used = np.unique(Q)
    renumber = -np.ones(len(P), int)
    renumber[used] = np.arange(len(used))
    P = P[used]
    Q = renumber[Q]
    print('kept', P.shape, Q.shape)
    return P, Q


def open_arm_edges(P, Q):
    """Directed boundary edges at the eight arm cuts."""
    directed = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    key = directed.min(1) * len(P) + directed.max(1)
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    boundary = directed[counts[inverse] == 1]
    s = np.hypot(P[:, 0], P[:, 1])
    phi = np.arctan2(P[:, 1], P[:, 0])
    s = s * np.cos(phi - ARM_PHI[nearest_arm(phi)])
    ok = (s[boundary] > TUBE_START - 14).all(1)
    print('open edges not at an arm cut:', int((~ok).sum()))
    return boundary[ok]


def project(P, iterations=2):
    """Pull vertices back on to the zero level of the distance function."""
    for _ in range(iterations):
        f = evaluate(P)
        g = gradient(P)
        gg = (g * g).sum(1) + 1e-3
        step = -(f / gg)[:, None] * g
        length = np.linalg.norm(step, axis=1, keepdims=True)
        step *= np.minimum(1, 1.2 / (length + 1e-9))
        P = P + step
    return P


def snap_rings(P, is_boundary):
    """Move the cut edges on to a flat ring just before the first tube ring."""
    d = arm_direction(nearest_arm(np.arctan2(P[is_boundary, 1], P[is_boundary, 0])))
    P[is_boundary] += d * ((TUBE_START - 3.0) - (P[is_boundary] * d).sum(1))[:, None]
    return P


def smooth_body(P, Q, boundary):
    """Even out the quads while staying on the surface."""
    E = edges_of(Q)
    degree = np.bincount(E.ravel(), minlength=len(P)).astype(np.float32)
    is_boundary = np.zeros(len(P), bool)
    is_boundary[boundary.ravel()] = True
    P = snap_rings(P, is_boundary)
    P = project(P, 2)
    for _ in range(4):
        m = neighbours_mean(P, E, degree)
        P[~is_boundary] += 0.45 * (m - P)[~is_boundary]
        P = project(P, 1)
        P = snap_rings(P, is_boundary)
    print('smoothed')
    return P


# ---------------------------------------------------------------- suckers
def place_suckers(seed=7):
    """Two rows per arm, spaced by their own size. The seat height is filled in later."""
    rng = np.random.default_rng(seed)
    suckers = []                    # arm, s, u, height, row side, twist, diameter, seed
    for a in range(8):
        for row in (1, -1):
            s = S_BASE + 6 + (0 if row > 0 else 4)
            while s < S_END[a] - 1.5:
                R = float(arm_R(s, a))
                x = (s - S_BASE) / ARM_LEN[a]
                grow = 0.42 + 0.58 * float(sstep(0.0, 0.24, x))
                d = max(0.55, 0.98 * R * grow)
                if a in (1, 2, 5, 6) and 0.20 < x < 0.30:
                    d *= 1.10       # enlarged suckers on arms 2 and 3
                d *= 1 + 0.05 * rng.standard_normal()
                centre = s + 0.55 * d
                u = row * 0.50 * R
                suckers.append((a, centre, u, 0, row, rng.normal(0, 0.10), d, rng.random()))
                s += 1.10 * d + 0.25
    suckers = np.array(suckers, np.float32)
    print('suckers', len(suckers), 'per arm', np.bincount(suckers[:, 0].astype(int)))
    return suckers


def seat_suckers(suckers):
    """Height of the underside of the arm where each sucker sits."""
    seat = []
    for (a, sc, u, _, _, _, d, _) in suckers:
        a = int(a)
        R = float(arm_R(sc, a))
        b = 0.74 * R
        v = -b * (1 - (abs(u) / R) ** 2.8) ** (1 / 2.8)
        bump = 0.13 * d if sc > TUBE_START + 5 else 0
        seat.append(v - bump)
    suckers[:, 3] = seat


# ---------------------------------------------------------------- arm tubes
def arm_outline(s, theta, a):
    """(u, v) on the arm outline at angle theta (0 = +u, 90 degrees = top)."""
    R = arm_R(s, a)
    c, z = np.cos(theta), np.sin(theta)
    b = np.where(z > 0, 0.86, 0.74) * R
    n = np.where(z > 0, 2.15, 2.8)
    r = (np.abs(c / R) ** n + np.abs(z / b) ** n) ** (-1 / n)
    return r * c, r * z


def raise_sucker_pads(U, W, rings, a, suckers):
    """Push the arm surface out into a low pad under every sucker (in place)."""
    for (_, sc, u, _, _, _, d, _) in suckers[suckers[:, 0] == a]:
        if sc < TUBE_START + 5:
            continue
        i0, i1 = np.searchsorted(rings, [sc - 1.2 * d, sc + 1.2 * d])
        if i1 <= i0:
            continue
        R = float(arm_R(sc, a))
        uu = U[i0:i1]
        vv = W[i0:i1]
        r2 = ((rings[i0:i1, None] - sc) / (0.50 * d)) ** 2 + ((uu - u) / (0.50 * d)) ** 2
        bump = 0.17 * d * np.exp(-r2 ** 1.5) * (vv < 0.1 * R)
        W[i0:i1] -= bump * 0.9
        U[i0:i1] += np.sign(u) * bump * 0.35


def tube_rings(a):
    """Ring positions along arm a, closer together towards the thin tip."""
    rings = [TUBE_START]
    while rings[-1] < S_END[a] - 0.4:
        rings.append(rings[-1] + max(0.55, 0.23 * float(arm_R(rings[-1], a))))
    rings[-1] = S_END[a] - 0.2
    return np.array(rings)


def boundary_loop(P, boundary, a):
    """The body's open ring at arm a as an ordered vertex list with its angles."""
    c, sn = math.cos(ARM_PHI[a]), math.sin(ARM_PHI[a])
    arm_of = nearest_arm(np.arctan2(P[:, 1], P[:, 0]))
    edges = boundary[(arm_of[boundary] == a).all(1)]
    following = {}
    for e0, e1 in edges:
        following[int(e0)] = int(e1)
    start = int(edges[0, 0])
    loop = [start]
    while True:
        n = following.get(loop[-1])
        if n is None or n == start or len(loop) > 5000:
            break
        loop.append(n)
    loop = np.array(loop)
    angle = np.arctan2(P[loop, 2], -P[loop, 0] * sn + P[loop, 1] * c)
    if np.sum(np.diff(np.unwrap(angle))) < 0:
        loop = loop[::-1]
        angle = angle[::-1]
    first = np.argmin(np.mod(angle, 2 * np.pi))
    loop = np.roll(loop, -first)
    angle = np.unwrap(np.roll(angle, -first))
    angle -= 2 * np.pi * np.floor(angle[0] / (2 * np.pi))
    return loop, angle


def zip_rings(loop, loop_angle, ring, ring_angle):
    """Triangles between two rings with different vertex counts, walking by angle."""
    i = j = 0
    n_loop, n_ring = len(loop), len(ring)
    ring_angle = np.append(ring_angle, ring_angle[0] + 2 * np.pi)
    loop_angle = np.append(loop_angle, loop_angle[0] + 2 * np.pi)
    tris = []
    while i < n_loop or j < n_ring:
        if j >= n_ring or (i < n_loop and loop_angle[i + 1] <= ring_angle[j + 1]):
            tris.append((loop[i % n_loop], loop[(i + 1) % n_loop], ring[j % n_ring]))
            i += 1
        else:
            tris.append((loop[i % n_loop], ring[(j + 1) % n_ring], ring[j % n_ring]))
            j += 1
    return np.array(tris)


def add_arm_tubes(P, Q, boundary, suckers):
    """Continue the eight arms as tubes and stitch them to the body."""
    M = TUBE_SIDES
    verts, quads, tris = [P], [Q], []
    n_verts = len(P)
    theta = (np.arange(M) + 0.5) / M * 2 * np.pi
    for a in range(8):
        rings = tube_rings(a)
        U, W = arm_outline(rings[:, None], theta[None, :], a)
        raise_sucker_pads(U, W, rings, a, suckers)
        end = np.clip((S_END[a] - rings) / 1.6, 0.05, 1) ** 0.5         # rounded tip
        U *= end[:, None]
        W *= end[:, None]
        c, sn = math.cos(ARM_PHI[a]), math.sin(ARM_PHI[a])
        pts = np.stack([rings[:, None] * c - U * sn, rings[:, None] * sn + U * c, W], -1).reshape(-1, 3)
        n = len(rings)
        idx = n_verts + np.arange(n * M).reshape(n, M)
        q = np.stack([idx[:-1], np.roll(idx, -1, 1)[:-1], np.roll(idx, -1, 1)[1:], idx[1:]], -1).reshape(-1, 4)
        verts.append(pts.astype(np.float32))
        quads.append(q[:, ::-1])
        # tip cap
        tip = n_verts + n * M
        verts.append(np.array([[S_END[a] * c, S_END[a] * sn, 0]], np.float32))
        tris.append(np.stack([idx[-1], np.full(M, tip), np.roll(idx[-1], -1)], 1)[:, ::-1])
        n_verts += n * M + 1
        loop, angle = boundary_loop(P, boundary, a)
        tris.append(zip_rings(loop, angle, idx[0], theta))
    V, Q, T = np.concatenate(verts), np.concatenate(quads), np.concatenate(tris)
    print('total verts', len(V), 'quads', len(Q), 'tris', len(T))
    return V, Q, T


def orient_outward(V, faces):
    """Flip faces that point inwards, judged by the distance gradient or the tube centre."""
    a, b, c = V[faces[:, 0]], V[faces[:, 1]], V[faces[:, 2]]
    normal = np.cross(b - a, c - a)
    centre = V[faces].mean(1)
    d = arm_direction(nearest_arm(np.arctan2(centre[:, 1], centre[:, 0])))
    outward = centre - d * (centre * d).sum(1)[:, None]
    body = np.hypot(centre[:, 0], centre[:, 1]) < TUBE_START - 4
    if body.any():
        outward[body] = gradient(centre[body].astype(np.float32))
    flipped = (normal * outward).sum(1) < 0
    faces[flipped] = faces[flipped][:, ::-1]
    return faces


# ---------------------------------------------------------------- binding and masks
def bind_to_arms(V, tube):
    """How each vertex follows its two neighbouring arms."""
    rho = np.hypot(V[:, 0], V[:, 1])
    phi = np.arctan2(V[:, 1], V[:, 0])
    g = np.mod(phi - ARM_PHI[0], 2 * np.pi) / SECTOR
    k0 = np.clip(np.floor(g).astype(int), 0, 7)
    f = g - k0
    k1 = (k0 + 1) % 8
    s0 = rho * np.cos(f * SECTOR)
    u0 = rho * np.sin(f * SECTOR)
    s1 = rho * np.cos((1 - f) * SECTOR)
    u1 = -rho * np.sin((1 - f) * SECTOR)
    R0 = np.zeros(len(V))
    R1 = R0.copy()
    for a in range(8):
        m = k0 == a
        R0[m] = arm_R(s0[m], a)
        m = k1 == a
        R1[m] = arm_R(s1[m], a)
    # inside an arm the weight is 0 or 1; it blends across the web between them
    total = u0 - u1
    m0 = np.minimum(R0 * 1.0, 0.40 * total)
    m1 = np.minimum(R1 * 1.0, 0.40 * total)
    t = np.clip((u0 - m0) / (total - m0 - m1 + 1e-6), 0, 1)
    w1 = 0.5 * t + 0.5 * (t * t * (3 - 2 * t))
    w1[tube] = np.round(f[tube])                    # a tube belongs to its own arm only
    z = V[:, 2]
    A = sstep(26, 84, rho) * (1 - sstep(14, 62, z))
    A[tube] = 1
    return dict(k0=k0, k1=k1, s0=s0, u0=u0, s1=s1, u1=u1, w1=w1, A=A), R0


def vertex_normals(V, Q):
    N = np.zeros_like(V)
    face = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    for i in range(4):
        np.add.at(N, Q[:, i], face)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    return N


def eye_masks(V):
    """1 around the eyes (eye) and right at the lids (lid)."""
    eye = np.zeros(len(V))
    lid = np.zeros(len(V))
    for side in (1, -1):
        c = EYE_C * np.array([1, side, 1])
        d = np.linalg.norm(V - c, axis=1)
        eye = np.maximum(eye, 1 - sstep(17.0, 25.0, d))
        lid = np.maximum(lid, 1 - sstep(14.0, 17.0, d))
    return eye, lid


def cavity_distance(V, chunk=400000):
    out = np.empty(len(V))
    for i in range(0, len(V), chunk):
        out[i:i + chunk] = sdf_mantle_cavity(V[i:i + chunk].astype(np.float32))
    return out


def skin_masks(V, Q, tube, binding, R0):
    """Masks for the materials. Also frees the siphon from the arms (binding['A'])."""
    rho = np.hypot(V[:, 0], V[:, 1])
    phi = np.arctan2(V[:, 1], V[:, 0])
    z = V[:, 2]
    normal = vertex_normals(V, Q)
    along_mantle = (V - NECK) @ MAX
    mantle = sstep(6, 34, along_mantle) * sstep(24, 48, z)
    armish = sstep(48, 78, rho) * (1 - sstep(18, 46, z)) * (1 - mantle)

    # dorsal: 1 on the upper skin, 0 on the sucker side
    arm = nearest_arm(phi)
    s = rho * np.cos(phi - ARM_PHI[arm])
    R = np.zeros(len(V))
    for a in range(8):
        R[arm == a] = arm_R(s[arm == a], a)
    dorsal_arm = sstep(-0.10, 0.62, z / (0.86 * R)) * sstep(-0.35, 0.35, normal[:, 2] + 0.15)
    dorsal = (1 - armish) * sstep(-0.95, -0.15, normal[:, 2]) + armish * dorsal_arm

    eye, lid = eye_masks(V)

    # inner: bare flesh inside the mantle opening and on the siphon
    pk = cavity_distance(V)
    siphon = np.minimum(cone(V, SIPH_A, SIPH_B, 13.0, 10.5), cone(V, SIPH_B, SIPH_C, 10.5, 9.2))
    siph = ((1 - sstep(0.4, 4.0, siphon)) * sstep(28, 40, V[:, 1])
            * sstep(6, 16, V[:, 2]) * (1 - sstep(48, 56, V[:, 2])))
    a_ = (V - MC) @ MAX
    opening = ((1 - sstep(0.4, 3.0, pk)) * sstep(-76, -66, a_)
               * (1 - sstep(-8, 4, a_)) * sstep(22, 34, z))
    inner = np.maximum(opening, siph)
    inner[tube] = 0

    along = np.clip((s - S_BASE) / ARM_LEN[arm], 0, 1)
    web = sstep(0.95, 1.6, np.minimum(binding['u0'], -binding['u1']) / np.maximum(R0, 1)) * armish
    web[tube] = 0

    # the siphon hangs from the head, never from the arms beneath it
    free = ((1 - sstep(1.5, 9.0, siphon)) * sstep(24, 36, V[:, 1])
            * sstep(12, 22, V[:, 2]) * (1 - sstep(50, 60, V[:, 2])))
    free[tube] = 0
    binding['A'] = binding['A'] * (1 - free)
    return dict(mantle=mantle, armish=armish, dorsal=dorsal, eye=eye, lid=lid,
                inner=inner, siph=siph, along=along, web=web, pk=pk)


def main(out):
    P, Q = polygonise_body()
    P, Q = keep_biggest_piece(P, cut_arms(P, Q))
    boundary = open_arm_edges(P, Q)
    P = smooth_body(P, Q, boundary)

    suckers = place_suckers()
    V, Q, T = add_arm_tubes(P, Q, boundary, suckers)
    Q = orient_outward(V, Q)
    T = orient_outward(V, T)

    tube = np.arange(len(V)) >= len(P)
    binding, R0 = bind_to_arms(V, tube)
    masks = skin_masks(V, Q, tube, binding, R0)
    seat_suckers(suckers)

    arrays = dict(V=V.astype(np.float32), Q=Q.astype(np.int32), T=T.astype(np.int32))
    for name, value in {**binding, **masks}.items():
        arrays[name] = value.astype(np.int8 if name in ('k0', 'k1') else np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, **arrays, suck=suckers, arm_len=ARM_LEN, s_end=S_END, phi=ARM_PHI)
    print('saved', out)


if __name__ == '__main__':
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and not sys.argv[1].endswith('.npz')):
        sys.exit('usage: python geo.py [out.npz]        (default: build/geo.npz)')
    main(sys.argv[1] if len(sys.argv) == 2 else os.path.join('build', 'geo.npz'))
