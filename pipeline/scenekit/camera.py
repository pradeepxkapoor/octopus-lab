"""Cameras: one move per film shot, and fixed views for studies."""
import math

import bpy
import numpy as np
from mathutils import Vector

from sim import ground

# Study views: lens, azimuth (degrees from +X), elevation, distance, target offset, f-stop, follow the head
STUDIES = {
    'hero': (27, 49, 6.5, 0.80, (0.03, 0.045, 0.030), 9.0, False),
    'face': (60, 72, 9, 0.52, (-0.02, 0.02, 0.055), 5.0, True),
    'siphon': (70, 78, 4, 0.62, (0.0, 0.03, 0.0), 8.0, True),
    'side': (40, 82, 10, 1.45, (-0.03, 0, 0.0), 8.0, True),
    'three': (36, 42, 18, 1.52, (0.055, -0.02, -0.01), 8.0, True),
    'top': (40, 60, 62, 1.45, (0, 0, 0), 8.0, True),
    'swim': (34, 68, 5, 1.38, (0.13, 0, -0.01), 8.0, True),
    'suckers': (70, 14, 10, 0.75, (0.24, 0.08, -0.03), 5.6, False)}

# Film shots: lens, f-stop, what the target follows,
# and keys of (second, azimuth, elevation, distance, target offset)
MOVES = {
    's_eye': (85, 15.0, 'eye', [
        (0, 72, 7, 0.325, (-0.010, 0, -0.003)), (4, 62, 5, 0.262, (-0.004, 0, -0.002))]),
    's_colour': (50, 8.0, 'world', [
        (0, 52, 14, 1.10, (-0.02, 0, 0.065)), (5, 43, 10, 0.88, (-0.02, 0, 0.085))]),
    's_reach': (28, 10.0, 'world', [
        (0, 27, 13, 0.80, (0.20, 0.035, 0.070)), (2.2, 23, 16, 0.84, (0.27, 0.055, 0.045)),
        (5, 15, 19, 0.80, (0.30, 0.065, 0.040))]),
    's_top': (35, 11.0, 'head', [
        (0, -12, 87, 1.86, (-0.05, 0.01, 0)), (4, 14, 87, 1.74, (-0.05, 0.01, 0))]),
    's_umbrella': (26, 8.0, 'world', [
        (0, 30, 0, 1.15, (0, 0, 0.20)), (1.2, 27, -9, 1.12, (0, 0, 0.32)),
        (2.6, 21, -20, 1.08, (-0.03, 0, 0.47)), (5, 12, -22, 0.88, (-0.05, 0, 0.47))]),
    's_jetexit': (32, 9.0, 'world', [
        (0, 76, 5, 1.52, (-0.24, 0, 0.17)), (7, 74, 5, 1.44, (-0.24, 0, 0.17))])}

NAMES = list(MOVES) + list(STUDIES)
CLAY_EYE_FSTOP = 5.0


def gaussian(sigma, radius):
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return k / k.sum()


def convolve_columns(x, k):
    return np.stack([np.convolve(x[:, i], k, 'valid') for i in range(x.shape[1])], 1)


def steady_head(ctx):
    """Head path with the small movements smoothed away."""
    path = ctx.anim['p'].astype(float)
    sigma = ctx.fps * 0.9
    r = int(3 * sigma)
    return convolve_columns(np.concatenate([np.repeat(path[:1], r, 0), path, np.repeat(path[-1:], r, 0)]),
                            gaussian(sigma, r))


def ease(x, sigma):
    """Smooth a path without holding its ends still (the ends are mirrored through themselves)."""
    r = int(3 * sigma + 1)
    x = np.asarray(x, float)
    if len(x) > r + 1:
        padded = np.concatenate([2 * x[:1] - x[r:0:-1], x, 2 * x[-1:] - x[-2:-r - 2:-1]])
    else:
        padded = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return convolve_columns(padded, gaussian(sigma, r))


def orbit(azimuth, elevation):
    """Unit vector from the target to the camera (angles in radians)."""
    return np.array([np.cos(azimuth) * np.cos(elevation), np.sin(azimuth) * np.cos(elevation), np.sin(elevation)])


def film_move(ctx):
    """Lens, f-stop, camera path and target path of a film shot."""
    lens, fstop, follows, keys = MOVES[ctx.shot]
    if ctx.shot == 's_eye' and not ctx.look:
        fstop = CLAY_EYE_FSTOP
    seconds = np.arange(ctx.frames) / ctx.fps
    rows = [[*key[1:4], *key[4]] for key in keys]
    values = np.stack([np.interp(seconds, [key[0] for key in keys], [row[j] for row in rows])
                       for j in range(6)], 1)
    values = ease(values, ctx.fps * 0.35)
    if follows == 'eye':
        base = ease(ctx.anim['eyes'][:, 0, :3], ctx.fps * 0.22)
    elif follows == 'head':
        base = steady_head(ctx)
    else:
        base = np.zeros((ctx.frames, 3))
    target = base + values[:, 3:]
    azimuth, elevation = np.radians(values[:, 0]), np.radians(values[:, 1])
    return lens, fstop, target + orbit(azimuth, elevation).T * values[:, 2:3], target, None


def sucker_view(ctx, head):
    """Close view of the suckers in the middle of the first arm."""
    S = ctx.geo['suck']
    arm = S[:, 0].astype(int)
    carriers = ctx.anim['firstc'].reshape(-1, 3, 3)
    along = (S[:, 1] - 38) / ctx.geo['arm_len'][arm]
    pick = (arm == 0) & (along > 0.42) & (along < 0.60)
    target = carriers[pick, 0].mean(0)
    outward = (carriers[pick, 2] - carriers[pick, 0]).mean(0)
    outward /= np.linalg.norm(outward)
    a = math.radians(49)
    towards_hero = head[0][:2] + 0.8 * np.array([math.cos(a), math.sin(a)]) - target[:2]
    towards_hero /= np.linalg.norm(towards_hero)
    side = 0.35 * outward[:2] + towards_hero
    return target, math.degrees(math.atan2(side[1], side[0]))


def study_view(ctx):
    """The same for a fixed study view."""
    lens, azimuth, elevation, distance, offset, fstop, follow = STUDIES[ctx.shot]
    head = steady_head(ctx)
    focus = None
    if ctx.shot == 'suckers':
        focus, azimuth = sucker_view(ctx, head)
        offset = tuple(focus - head[0])
        elevation, distance, lens = 24, 0.34, 50
    target = (head if follow else np.repeat(head[:1], ctx.frames, 0)) + np.array(offset)
    position = target + orbit(math.radians(azimuth), math.radians(elevation)) * distance
    return lens, fstop, position, target, focus


def add_focus(ctx, camera, target, focus):
    """Depth of field: an empty that the camera focuses on."""
    camera.data.dof.use_dof = ctx.look
    o = ctx.add('Focus', None)
    if not ctx.look:
        return
    camera.data.dof.focus_object = o
    if focus is not None:
        o.location = focus
    elif not ctx.film:
        o.constraints.new('COPY_LOCATION').target = bpy.data.objects['Eye L']
    else:
        for f in range(ctx.frames):
            eye = ctx.anim['eyes'][f, 0]
            if ctx.changes_skin:                    # sharp on the front of the pupil
                o.location = Vector(eye[:3] + 0.0122 * eye[3:].reshape(3, 3)[:, 2])
            else:
                o.location = Vector(target[f])
            o.keyframe_insert('location', frame=f + 1)


def add_camera(ctx):
    """Create and animate the camera. Returns its path and its target path."""
    lens, fstop, position, target, focus = film_move(ctx) if ctx.film else study_view(ctx)
    floor = ground(position[:, 0] * 1000, position[:, 1] * 1000) * 0.001 + 0.055
    position[:, 2] = np.maximum(position[:, 2], floor)      # never under the sand

    camera = ctx.add('Camera', bpy.data.cameras.new('Camera'))
    ctx.scene.camera = camera
    camera.data.sensor_width = 36
    camera.data.clip_start = 0.01
    camera.data.clip_end = 200
    camera.data.lens = lens
    camera.data.dof.aperture_fstop = fstop
    camera.rotation_mode = 'QUATERNION'
    previous = None
    for f in range(ctx.frames):
        q = (Vector(target[f]) - Vector(position[f])).to_track_quat('-Z', 'Y')
        if previous is not None and q.dot(previous) < 0:
            q.negate()
        previous = q
        camera.location = position[f]
        camera.rotation_quaternion = q
        camera.keyframe_insert('location', frame=f + 1)
        camera.keyframe_insert('rotation_quaternion', frame=f + 1)
    add_focus(ctx, camera, target, focus)
    return position, target
