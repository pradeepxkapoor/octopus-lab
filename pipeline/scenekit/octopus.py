"""The animal: skin, suckers and eyes, driven by the baked caches."""
import math

import bpy
import numpy as np
from mathutils import Matrix

from . import materials
from .meshes import (add_attribute, geometry_group, mesh_from, play_cache, subdivide,
                     subdivide_by_pixel, tint)
from .nodes import Nodes

EYE_RADIUS = 0.0132             # metres
SUCKER_SHAPES = 4


# ------------------------------------------------------------------ colour wave and skin spikes
def wave_time(V):
    """When the colour wave reaches each point: 0 at the eyes, 1 far away. Slightly ragged."""
    d = np.minimum(np.linalg.norm(V - [5, 36, 87], axis=1), np.linalg.norm(V - [5, -36, 87], axis=1))
    w = np.clip(d / 640, 0, 1) ** 0.72
    return np.clip(w + 0.022 * np.sin(V[:, 0] * 0.11 + 1) * np.sin(V[:, 1] * 0.10)
                   + 0.016 * np.sin(V[:, 2] * 0.16 + V[:, 0] * 0.05), 0, 1)


def place_spikes(geo, seed=9):
    """Spread skin spikes evenly over the upper skin. Returns positions, heights, radii (mm)."""
    V = geo['V'].astype(float)
    r = np.random.default_rng(seed)
    allowed = np.nonzero((geo['dorsal'] > 0.80) & (geo['inner'] < 0.05) & (geo['eye'] < 0.05)
                         & (geo['along'] < 0.62) & (geo['web'] < 0.6))[0]
    r.shuffle(allowed)
    # one tall spike above each eye, then as many as fit
    points = [np.array([6.0, 33.0, 112.0]), np.array([6.0, -33.0, 112.0])]
    heights, radii = [13.0, 13.0], [8.5, 8.5]
    grid = {}
    around = (-1, 0, 1)
    for i in allowed:
        p = V[i]
        along = geo['along'][i]
        on_mantle = geo['mantle'][i] > 0.5
        spacing = 15.0 if on_mantle else 12.5 * (1 - 0.5 * along)
        cell = tuple((p // 15).astype(int))
        near = [q for a in around for b in around for c in around
                for q in grid.get((cell[0] + a, cell[1] + b, cell[2] + c), ())]
        if near and np.min(np.linalg.norm(np.array(near) - p, axis=1)) < spacing:
            continue
        grid.setdefault(cell, []).append(p)
        size = r.uniform(0.55, 1.15)
        points.append(p)
        heights.append((7.8 if on_mantle else 4.8 * (1 - 0.75 * along)) * size)
        radii.append((6.6 if on_mantle else 4.9 * (1 - 0.6 * along)) * (0.8 + 0.25 * size))
    print('PAPILLAE', len(points))
    return np.array(points), np.array(heights), np.array(radii)


def add_spike_attributes(ctx, me):
    """Photoreal look: every skin point knows its nearest spike, and the material raises it."""
    geo = ctx.geo
    V = geo['V'].astype(float)
    points, heights, radii = place_spikes(geo)
    nearest = np.concatenate([((V[i:i + 8000, None] - points[None]) ** 2).sum(2).argmin(1)
                              for i in range(0, len(V), 8000)])
    height = heights[nearest]
    for faces in (geo['Q'], geo['T']):          # nothing may rise on a border between two spikes
        border = (nearest[faces] != nearest[faces[:, :1]]).any(1)
        height[faces[border].ravel()] = 0
    add_attribute(me, 'wave', wave_time(V))
    add_attribute(me, 'po', V - points[nearest], 'FLOAT_VECTOR')
    add_attribute(me, 'pr', radii[nearest])
    add_attribute(me, 'ph', height)


def add_clay_colours(ctx, me):
    """Pale and red vertex colours for the clay look."""
    geo = ctx.geo
    V = geo['V'].astype(float)
    dorsal = geo['dorsal'][:, None]
    inner = np.maximum(geo['inner'], geo['eye'] * 0.7)[:, None]
    mottle = (0.5 + 0.5 * np.sin(V[:, 0] * 0.071 + 2 * np.sin(V[:, 1] * 0.05))
              * np.sin(V[:, 1] * 0.083 + 1.5 * np.sin(V[:, 2] * 0.06 + V[:, 0] * 0.03)))[:, None]
    pale = (np.array([0.56, 0.44, 0.31]) * (0.80 + 0.32 * mottle) * dorsal
            + np.array([0.68, 0.52, 0.42]) * (1 - dorsal))
    red = (np.array([0.36, 0.048, 0.020]) * (0.66 + 0.62 * mottle) * dorsal
           + np.array([0.50, 0.105, 0.042]) * (1 - dorsal))
    pale = pale * (1 - 0.5 * inner) + np.array([0.60, 0.38, 0.26]) * 0.5 * inner
    red = red * (1 - 0.6 * inner) + np.array([0.56, 0.17, 0.07]) * 0.6 * inner
    tint(me, red, 'clay')
    tint(me, pale, 'cpale', False)
    tint(me, red, 'cred', False)


def spike_points(ctx):
    """Hidden point cloud that holds the spikes for the clay geometry nodes."""
    points, heights, radii = place_spikes(ctx.geo)
    me = bpy.data.meshes.new('papillae')
    me.vertices.add(len(points))
    me.vertices.foreach_set('co', np.array(points, np.float32).ravel())
    me.update()
    add_attribute(me, 'ph', heights)
    add_attribute(me, 'pr', radii)
    o = ctx.add('papillae', me)
    o.hide_render = True
    o.hide_viewport = False
    return o


def add_clay_skin_change(ctx, o):
    """Clay version of the colour wave and the spikes, as geometry nodes."""
    add_attribute(o.data, 'wave', wave_time(ctx.geo['V'].astype(float)))
    add_clay_colours(ctx, o.data)
    spikes = spike_points(ctx)
    if ctx.changes_skin:
        subdivide(o, 'smooth', 1, 1)

    g = geometry_group('skin state')
    k = Nodes(g)
    group_in = k.node('NodeGroupInput')
    group_out = k.node('NodeGroupOutput')

    def named(name, kind='FLOAT'):
        node = k.node('GeometryNodeInputNamedAttribute', data_type=kind)
        node.inputs['Name'].default_value = name
        return k.active_out(node, 'Attribute')

    def store(geometry, name, value, kind='FLOAT'):
        node = k.node('GeometryNodeStoreNamedAttribute', data_type=kind, domain='POINT')
        node.inputs['Name'].default_value = name
        k.link(geometry, node.inputs['Geometry'])
        k.set(node, 'Value', value)
        return node

    recorded = ctx.anim.files
    front = k.keyed_value(ctx.anim['front'] if 'front' in recorded else np.ones(ctx.frames))
    spike = k.keyed_value(ctx.anim['spike'] if 'spike' in recorded else np.full(ctx.frames, 0.0))
    wave = named('wave')
    turned = k.smooth(0.0, 0.17, front * 1.18 - wave)
    risen = k.smooth(0.0, 0.26, spike * 1.27 - wave)

    # look up the nearest spike in rest space
    info = k.node('GeometryNodeObjectInfo')
    info.inputs['Object'].default_value = spikes
    cloud = info.outputs['Geometry']
    nearest = k.node('GeometryNodeSampleNearest', domain='POINT')
    k.link(cloud, nearest.inputs['Geometry'])
    k.link(named('rest', 'FLOAT_VECTOR'), nearest.inputs['Sample Position'])

    def of_nearest(field, kind='FLOAT'):
        node = k.node('GeometryNodeSampleIndex', data_type=kind, domain='POINT')
        k.link(cloud, node.inputs['Geometry'])
        k.set(node, 'Value', field)
        k.link(nearest, node.inputs['Index'])
        return k.active_out(node)

    centre = of_nearest(k.out(k.node('GeometryNodeInputPosition')), 'FLOAT_VECTOR')
    distance = k.vector('DISTANCE', named('rest', 'FLOAT_VECTOR'), centre, output='Value')
    cone = (1.0 - distance / of_nearest(named('pr'))).maximum(0.0) ** 1.45
    lift = ((cone * of_nearest(named('ph'))) * risen) * 0.001
    raised = k.node('GeometryNodeSetPosition')
    k.link(group_in, raised.inputs['Geometry'])
    k.link(k.scale(k.out(k.node('GeometryNodeInputNormal')), lift), raised.inputs['Offset'])
    colour = k.mix(turned, named('cpale', 'FLOAT_COLOR'), named('cred', 'FLOAT_COLOR'))
    colour = k.mix((cone * risen) * 0.42, colour, (0.78, 0.40, 0.24))
    stored = store(raised, 'clay', colour, 'FLOAT_COLOR')
    stored = store(stored, 'morph', turned)
    stored = store(stored, 'spk', cone * risen)
    k.link(stored, group_out.inputs[0])
    o.modifiers.new('skin state', 'NODES').node_group = g


def add_skin(ctx):
    geo = ctx.geo
    me = mesh_from('Octopus skin', ctx.anim['first'], [geo['Q'], geo['T']])
    add_attribute(me, 'rest', geo['V'], 'FLOAT_VECTOR')
    for name in ('mantle', 'armish', 'dorsal', 'eye', 'inner', 'along', 'web'):
        add_attribute(me, name, geo[name])
    me.materials.append(materials.skin_material(ctx) if ctx.look else materials.flat('skin', (0.62, 0.20, 0.12)))
    o = ctx.add('Octopus', me)
    play_cache(o, ctx.cache_file('skin.pc2'))
    if ctx.look:
        if ctx.changes_skin:
            add_spike_attributes(ctx, me)
        subdivide_by_pixel(o, 'detail', ctx.dice).adaptive_space = 'PIXEL'
    else:
        add_clay_skin_change(ctx, o)


# ------------------------------------------------------------------ suckers
# radius, height, and position along the profile: stalk, flared cup, deep central chamber
SUCKER_PROFILE = np.array([
    (0.40, -0.06, 0.0), (0.33, 0.06, .1), (0.335, 0.16, .2), (0.41, 0.25, .3), (0.485, 0.315, .4),
    (0.505, 0.36, .47), (0.485, 0.395, .52), (0.43, 0.395, .57), (0.33, 0.35, .64), (0.235, 0.305, .70),
    (0.175, 0.285, .76), (0.140, 0.24, .84), (0.150, 0.15, .92), (0.08, 0.09, .97), (0.0, 0.08, 1.0)])


def sucker_mesh(name, seed, sides):
    """One slightly irregular sucker, turned on a lathe. Its diameter is 1."""
    r = np.random.default_rng(seed)
    theta = np.arange(sides) / sides * 2 * math.pi
    wobble = (1 + 0.045 * np.sin(2 * theta + r.uniform(0, 6)) + 0.03 * np.sin(3 * theta + r.uniform(0, 6)))
    V, position = [], []
    for radius, z, t in SUCKER_PROFILE[:-1]:
        rim = math.exp(-((t - .5) / .15) ** 2)
        tilt = 0.035 * rim * np.sin(theta + r.uniform(0, 6))
        ring = radius * (1 + (wobble - 1) * rim)
        V.append(np.stack([ring * np.cos(theta), ring * np.sin(theta), z + tilt], 1))
        position += [t] * sides
    V.append(np.array([[0, 0, SUCKER_PROFILE[-1][1]]]))
    position.append(1.0)
    rings = len(SUCKER_PROFILE) - 1
    i = np.arange(rings * sides).reshape(rings, sides)
    quads = np.stack([i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]], -1).reshape(-1, 4)
    tris = np.stack([i[-1], np.roll(i[-1], -1), np.full(sides, rings * sides)], 1)
    me = mesh_from(name, np.concatenate(V), [quads, tris])
    add_attribute(me, 'prof', position)
    return me


def sucker_shapes(ctx):
    """A small library of sucker shapes, reused for all suckers."""
    material = materials.sucker_material(ctx) if ctx.look else materials.flat('suck', (0.90, 0.72, 0.66))
    library = bpy.data.collections.new('sucker shapes')
    for i in range(SUCKER_SHAPES):
        me = sucker_mesh(f'sucker{i}', i, 20 if ctx.look else 10)
        me.materials.append(material)
        o = bpy.data.objects.new(f'sucker{i}', me)
        library.objects.link(o)
        if ctx.look:
            subdivide(o, 's', 1, 1)
        else:
            prof = np.array([x.value for x in me.attributes['prof'].data])[:, None]
            tint(me, np.where(prof > .8, [[0.30, 0.10, 0.07]],
                              np.where(prof > .35, [[0.80, 0.58, 0.50]], [[0.50, 0.14, 0.07]])))
    return library


def sucker_carriers(ctx):
    """One triangle per sucker: base, tip of its X axis, tip of its own axis."""
    geo = ctx.geo
    S = geo['suck']
    n = len(S)
    me = mesh_from('carriers', ctx.anim['firstc'], [np.arange(n * 3).reshape(-1, 3)])
    arm = S[:, 0].astype(int)
    add_attribute(me, 'along', np.repeat(np.clip((S[:, 1] - 38) / geo['arm_len'][arm], 0, 1), 3))
    c, s = np.cos(geo['phi'][arm]), np.sin(geo['phi'][arm])
    rest = np.stack([S[:, 1] * c - S[:, 2] * s, S[:, 1] * s + S[:, 2] * c, S[:, 3]], 1)
    add_attribute(me, 'wave', np.repeat(wave_time(rest), 3))
    return me


def add_suckers(ctx):
    """Place a sucker shape on every carrier triangle with geometry nodes."""
    library = sucker_shapes(ctx)
    o = ctx.add('Suckers', sucker_carriers(ctx))
    play_cache(o, ctx.cache_file('suck.pc2'))
    g = geometry_group('suckers')
    k = Nodes(g)
    group_in = k.node('NodeGroupInput')
    group_out = k.node('NodeGroupOutput')
    index = k.out(k.node('GeometryNodeInputIndex'))
    position = k.out(k.node('GeometryNodeInputPosition'))

    def corner(offset):
        """Position of another corner of the same triangle, relative to this one."""
        node = k.node('GeometryNodeFieldAtIndex', data_type='FLOAT_VECTOR', domain='POINT')
        k.set(node, 'Index', index + offset)
        k.set(node, 'Value', position)
        return k.vector('SUBTRACT', k.active_out(node), position)

    x_axis, z_axis = corner(1.0), corner(2.0)
    diameter = k.vector('LENGTH', z_axis, output='Value')
    rotation = k.node('FunctionNodeAxesToRotation', {0: z_axis, 1: x_axis}, primary_axis='Z', secondary_axis='X')
    first_corner = k.node('FunctionNodeCompare', data_type='FLOAT', operation='LESS_THAN')
    k.set(first_corner, 'A', index % 3.0)
    k.set(first_corner, 'B', 0.5)
    shapes = k.node('GeometryNodeCollectionInfo')
    shapes.inputs['Collection'].default_value = library
    shapes.inputs['Separate Children'].default_value = True
    shapes.inputs['Reset Children'].default_value = True
    place = k.node('GeometryNodeInstanceOnPoints')
    k.link(group_in, place.inputs['Points'])
    k.link(first_corner, place.inputs['Selection'])
    k.link(shapes, place.inputs['Instance'])
    place.inputs['Pick Instance'].default_value = True
    k.set(place, 'Instance Index', (index / 3.0).floor())
    k.link(rotation, place.inputs['Rotation'])
    k.link(diameter, place.inputs['Scale'])
    k.link(place, group_out.inputs[0])
    o.modifiers.new('suckers', 'NODES').node_group = g


# ------------------------------------------------------------------ eyes
def tint_eye(me):
    """Clay eye: dark bar pupil in a golden iris, painted on the vertices."""
    v = np.array([v.co[:] for v in me.vertices]) / EYE_RADIUS
    x, y = v[:, 0], v[:, 1] + 0.05 * v[:, 0] ** 2
    to_bar = np.hypot(np.maximum(np.abs(x) - 0.47, 0), y)
    radius = np.hypot(v[:, 0], v[:, 1])
    dark = [[0.10, 0.035, 0.025]]
    c = np.where((radius > 0.80)[:, None], dark, [[0.72, 0.34, 0.08]])
    c = np.where((to_bar < 0.20)[:, None], [[0.90, 0.62, 0.26]], c)
    c = np.where((to_bar < 0.115)[:, None], [[0.004, 0.004, 0.005]], c)
    tint(me, np.where((v[:, 2] < 0)[:, None], dark, c))


def add_eyes(ctx):
    """Two eyeballs with baked position and rotation."""
    material = materials.eye_material(ctx) if ctx.look else materials.flat('eye', (0.04, 0.03, 0.03))
    for e, name in enumerate(('Eye L', 'Eye R')):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=EYE_RADIUS, segments=192, ring_count=96 if ctx.look else 144)
        o = bpy.context.object
        o.name = name
        o.data.materials.append(material)
        o.data.polygons.foreach_set('use_smooth', [True] * len(o.data.polygons))
        o.rotation_mode = 'QUATERNION'
        if not ctx.look:
            tint_eye(o.data)
        previous = None
        for f in range(ctx.frames):
            row = ctx.anim['eyes'][f, e]
            q = Matrix(row[3:].reshape(3, 3).tolist()).to_quaternion()
            if previous is not None and q.dot(previous) < 0:
                q.negate()
            previous = q
            o.location = row[:3]
            o.rotation_quaternion = q
            o.keyframe_insert('location', frame=f + 1)
            o.keyframe_insert('rotation_quaternion', frame=f + 1)


def add_octopus(ctx):
    add_skin(ctx)
    add_suckers(ctx)
    add_eyes(ctx)
