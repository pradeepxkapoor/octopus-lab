"""The set: sand, rocks, grit, the launch cloud and drifting particles.

One random generator runs through add_rocks, add_grit, add_foot_stones and
add_drifting_particles, in that order. Changing the order moves every stone.
"""
import glob
import math
import os

import bpy
import numpy as np
from mathutils import Matrix

from sim import ground

from . import materials
from .meshes import grid_faces, mesh_from, play_cache, subdivide_by_pixel, tint

# x, y, size of the large background rocks, metres from the centre of the set
LARGE_ROCKS = [(-1.15, -1.15, .50), (-1.6, 0.30, .42), (-1.05, 1.35, .40), (-2.2, -0.5, .75), (-2.6, 1.6, .9),
               (0.25, -1.75, .55), (0.35, 1.75, .50), (1.6, 1.8, .5), (-0.9, -2.4, .7), (-3.4, -1.9, 1.1),
               (2.2, -1.6, .6)]


def rise(distance, x, y):
    """The seabed climbs away from the animal so the horizon is never bare."""
    return (np.clip(distance - 1.6, 0, 9) ** 1.3 * 0.05
            * (0.6 + 0.4 * np.sin(x * 1.3 + 1) * np.cos(y * 1.1)))


def rise_at(distance, x, y):
    """rise() for a single point."""
    return (max(0, distance - 1.6) ** 1.3 * 0.05
            * (0.6 + 0.4 * math.sin(x * 1.3 + 1) * math.cos(y * 1.1)))


def sand_height(x, y):
    """Sand height in metres at (x, y) in metres, without rocks."""
    return ground(x * 1000, y * 1000, False) * 0.001


# ------------------------------------------------------------------ sand and the reach rock
def add_sand(ctx, extent=9.0, n=500):
    """Square sheet of sand, finest in the middle."""
    x = np.linspace(-1, 1, n)
    x = np.sign(x) * np.abs(x) ** 1.8 * extent
    centre = ctx.centre
    X, Y = np.meshgrid(x + centre[0], x + centre[1], indexing='ij')
    Z = sand_height(X, Y)
    if ctx.look:
        Z = Z + rise(np.hypot(X - centre[0], Y - centre[1]), X, Y)
    me = mesh_from('seabed', np.stack([X, Y, Z], -1).reshape(-1, 3), [grid_faces(n, n)])
    o = ctx.add('Seabed', me)
    if ctx.look:
        me.materials.append(materials.sand_material(ctx))
        subdivide_by_pixel(o, 'd', ctx.dice * (12.0 if ctx.shot == 's_eye' else 3.2))
    else:
        tint(me, (0.40, 0.335, 0.245))
        me.materials.append(materials.flat('bed', (0.50, 0.47, 0.42)))


def add_reach_rocks(ctx):
    """The rock the arm lies on. Its shape is the same one the simulation used."""
    for cx, cy, half_length, half_width, *_ in ctx.anim['rocks']:
        size = max(half_length, half_width) * 1.25
        axis = np.arange(-size, size, 2.6)
        X, Y = np.meshgrid(cx + axis, cy + axis, indexing='ij')
        sand = ground(X, Y, False)
        Z = ground(X, Y)
        above = np.clip((Z - sand) / 14.0, 0, 1)
        if ctx.look:                            # sink the edge smoothly below the sand
            Z = Z - 16 * (1 - above * above * (3 - 2 * above))
        else:
            Z = np.where(Z - sand < 1.5, sand - 14, Z)
        n = len(axis)
        me = mesh_from('Rock', np.stack([X, Y, Z], -1).reshape(-1, 3) * 0.001, [grid_faces(n, n)])
        o = ctx.add('Reach rock', me)
        if ctx.look:
            me.materials.append(materials.reach_rock_material(ctx))
            subdivide_by_pixel(o, 'd', ctx.dice * 1.6)
        else:
            tint(me, (0.23, 0.215, 0.19))


# ------------------------------------------------------------------ the launch cloud
def add_grain_cloud(ctx):
    """Flying sand grains, one triangle each (jetexit)."""
    first = np.load(ctx.cache_file('sand_first.npy'))
    me = mesh_from('Sand grains', first, [np.arange(len(first)).reshape(-1, 3)])
    o = ctx.add('Sand cloud', me)
    play_cache(o, ctx.cache_file('sand.pc2'))
    o.visible_shadow = False
    if ctx.look:
        me.materials.append(materials.grains_material(ctx))
    else:
        tint(me, (0.92, 0.84, 0.70))


def add_silt(ctx):
    """The soft silt volume written by silt.py, if it is there."""
    files = sorted(glob.glob(ctx.cache_file('silt', '*.vdb')))
    if not files:
        print('NO SILT: run silt.py for the soft part of the cloud')
        return
    volume = bpy.data.volumes.new('Silt')
    volume.filepath = files[0]
    volume.is_sequence = True
    volume.frame_start = int(os.path.basename(files[0])[:4])
    volume.frame_offset = volume.frame_start - 1
    volume.frame_duration = len(files)
    volume.sequence_mode = 'CLIP'
    ctx.add('Silt cloud', volume)
    volume.materials.append(materials.silt_material())


# ------------------------------------------------------------------ rocks and stones
def import_rocks(ctx):
    """Load the scanned rocks, centre them, scale them to size 1 and hide the originals."""
    folder = ctx.asset_folder('rock-moss-set-02')
    model = sorted(glob.glob(os.path.join(folder, '**', '*.gl[tb]*'), recursive=True))[0]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=model)
    rocks = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    for o in rocks:
        world = o.matrix_world.copy()
        o.parent = None
        v = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get('co', v)
        v = v.reshape(-1, 3) @ np.array(world.to_3x3()).T
        v -= np.array([v[:, 0].mean(), v[:, 1].mean(), v[:, 2].min()])
        v /= np.abs(v).max()
        o.data.vertices.foreach_set('co', v.astype(np.float32).ravel())
        o.data.update()
        o.matrix_world = Matrix()
        o.hide_render = True
    for m in {m for o in rocks for m in o.data.materials if m}:
        materials.weather_rock(ctx, m)
    return [o.data for o in rocks]


def add_rocks(ctx, shapes, rng):
    """Large rocks at fixed places and 80 small ones at random, none in the animal's way."""
    centre = ctx.scatter_centre
    path = ctx.anim['p'][:, :2]
    spots = list(LARGE_ROCKS)
    for _ in range(80):
        a = rng.uniform(0, 6.283)
        r = rng.uniform(0.75, 4.5)
        spots.append((r * math.cos(a), r * math.sin(a), 0.02 + 0.10 * rng.random() ** 3))
    for i, (x, y, s) in enumerate(spots):
        x += centre[0]
        y += centre[1]
        if np.min(np.hypot(path[:, 0] - x, path[:, 1] - y)) < 0.62 + s * 0.8:
            continue
        o = ctx.add(f'rock{i}', shapes[int(rng.integers(len(shapes)))])
        z = sand_height(x, y) + rise_at(math.hypot(x - centre[0], y - centre[1]), x, y)
        o.location = (x, y, z - 0.16 * s)
        o.scale = (s, s * rng.uniform(.8, 1.1), s * rng.uniform(.7, 1.0))
        o.rotation_euler = (rng.normal(0, .12), rng.normal(0, .12), rng.uniform(0, 6.28))


def add_grit(ctx, shapes, rng, middle, n=4200):
    """Small stones, denser near the animal."""
    for _ in range(n):
        r = 1.35 * rng.random() ** 0.62
        a = rng.uniform(0, 6.283)
        x = middle[0] + r * math.cos(a)
        y = middle[1] + r * math.sin(a)
        s = 0.0012 + 0.011 * rng.random() ** 5
        if r > 0.7:
            s *= 1.0 + 1.6 * rng.random() ** 3
        o = ctx.add('grit', shapes[int(rng.integers(len(shapes)))])
        o.location = (x, y, sand_height(x, y) - 0.1 * s)
        o.scale = (s, s * rng.uniform(.6, 1), s * rng.uniform(.4, .8))
        o.rotation_euler = (rng.uniform(-.4, .4), rng.uniform(-.4, .4), rng.uniform(0, 6.28))


def add_foot_stones(ctx, shapes, rng):
    """Stones around the foot of the reach rock, except where the arm passes."""
    cx, cy, half_length, half_width, turn, *_ = ctx.anim['rocks'][0]
    for _ in range(54):
        a = rng.uniform(0, 6.283)
        q = rng.uniform(0.86, 1.16)
        u, v = half_length * q * math.cos(a), half_width * q * math.sin(a)
        x = cx + u * math.cos(turn) - v * math.sin(turn)
        y = cy + u * math.sin(turn) + v * math.cos(turn)
        if x < 235 or abs(y - (18 + 0.218 * (x - 33))) < 70:
            continue
        s = 0.010 + 0.042 * rng.random() ** 2.2
        o = ctx.add('foot stone', shapes[int(rng.integers(len(shapes)))])
        o.location = (x * 0.001, y * 0.001, ground(x, y, False) * 0.001 - 0.22 * s)
        o.scale = (s, s * rng.uniform(.7, 1), s * rng.uniform(.5, .9))
        o.rotation_euler = (rng.uniform(-.3, .3), rng.uniform(-.3, .3), rng.uniform(0, 6.28))


class DriftingParticles:
    """Specks in the water, one small octahedron each, drifting slowly."""

    def __init__(self, ctx, rng, middle, n=1500):
        self.centres = np.stack([rng.uniform(-1.8, 1.8, n) + middle[0], rng.uniform(-1.8, 1.8, n) + middle[1],
                                 rng.uniform(0.02, 1.0, n)], 1)
        radius = 0.00022 + 0.00075 * rng.random(n) ** 4
        corners = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
        self.vertices = (self.centres[:, None]
                         + corners[None] * radius[:, None, None] * rng.uniform(0.6, 1.2, (n, 6, 1)))
        faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
        faces = (np.arange(n)[:, None, None] * 6 + faces[None]).reshape(-1, 3)
        self.mesh = mesh_from('particles', self.vertices.reshape(-1, 3), [faces])
        self.mesh.materials.append(materials.drifting_material(ctx))
        o = ctx.add('Drifting particles', self.mesh)
        o.visible_shadow = False
        seconds = ctx.frames / ctx.fps
        for frame, place in ((1, (0, 0, 0)), (ctx.frames, (0.012 * seconds, 0.006 * seconds, -0.004 * seconds))):
            o.location = place
            o.keyframe_insert('location', frame=frame)

    def clear_lens(self, camera_path):
        """Move specks that come too close to the camera under the seabed."""
        gap = np.min(np.linalg.norm(self.centres[:, None] - camera_path[None, ::6], axis=2), axis=1)
        v = self.vertices.copy()
        v[gap < 0.42, :, 2] = -3.0
        self.mesh.vertices.foreach_set('co', v.astype(np.float32).ravel())
        self.mesh.update()


def clear_view(ctx, camera_path, target_path):
    """Remove rocks that stand between the lens and the animal."""
    for o in [o for o in ctx.collection.objects if o.name.startswith('rock')]:
        place = np.array(o.location)
        size = max(o.scale) * 1.15
        for f in range(0, ctx.frames, 6):
            c = camera_path[f]
            line = target_path[f] - c
            h = np.clip(((place - c) @ line) / (line @ line), -0.15, 0.75)
            clearance = size + 0.10 + 0.32 * max(h, 0) * np.linalg.norm(line)
            if np.linalg.norm(place - c - h * line) < clearance:
                bpy.data.objects.remove(o)
                break


def add_seabed(ctx):
    """Build the whole set. Returns the drifting particles (photoreal look only)."""
    add_sand(ctx)
    if ctx.has_rock:
        add_reach_rocks(ctx)
    if os.path.exists(ctx.cache_file('sand.pc2')):
        add_grain_cloud(ctx)
        if ctx.look:
            add_silt(ctx)
    if not ctx.look:
        return None
    shapes = import_rocks(ctx)
    rng = np.random.default_rng(12)
    path = ctx.anim['p'][:, :2]
    middle = ctx.centre[:2] if ctx.film else path[len(path) // 2]
    add_rocks(ctx, shapes, rng)
    add_grit(ctx, shapes, rng, middle)
    if ctx.has_rock:
        add_foot_stones(ctx, shapes, rng)
    return DriftingParticles(ctx, rng, middle)
