"""Meshes, attributes and point caches."""
import bpy
import numpy as np


def mesh_from(name, vertices, faces):
    """Smooth-shaded mesh from vertices and a list of face arrays (quads, triangles)."""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(vertices))
    me.vertices.foreach_set('co', np.asarray(vertices, np.float32).ravel())
    corners = np.concatenate([f.ravel() for f in faces])
    starts = []
    offset = 0
    for f in faces:
        starts.append(offset + np.arange(len(f)) * f.shape[1])
        offset += f.size
    starts = np.concatenate(starts)
    me.loops.add(len(corners))
    me.loops.foreach_set('vertex_index', corners.astype(np.int32))
    me.polygons.add(len(starts))
    me.polygons.foreach_set('loop_start', starts.astype(np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', np.ones(len(starts), bool))
    return me


def grid_faces(rows, columns):
    """Quads of a rows x columns grid of vertices."""
    i = np.arange(rows * columns).reshape(rows, columns)
    return np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)


def add_attribute(me, name, values, kind='FLOAT'):
    a = me.attributes.new(name, kind, 'POINT')
    a.data.foreach_set('vector' if kind == 'FLOAT_VECTOR' else 'value', np.asarray(values, np.float32).ravel())


def tint(me, rgb, name='clay', active=True):
    """Vertex colour for the clay look."""
    a = me.attributes.new(name, 'FLOAT_COLOR', 'POINT')
    c = np.ones((len(me.vertices), 4), np.float32)
    c[:, :3] = rgb
    a.data.foreach_set('color', c.ravel())
    if active:
        me.color_attributes.active_color = me.color_attributes[name]
        me.color_attributes.render_color_index = me.color_attributes.find(name)


def play_cache(o, path):
    """Drive an object's vertices from a .pc2 file."""
    m = o.modifiers.new('cache', 'MESH_CACHE')
    m.cache_format = 'PC2'
    m.filepath = path
    m.frame_start = 1
    m.interpolation = 'LINEAR'
    m.play_mode = 'SCENE'
    m.deform_mode = 'OVERWRITE'


def subdivide(o, name, viewport, render):
    m = o.modifiers.new(name, 'SUBSURF')
    m.levels = viewport
    m.render_levels = render
    return m


def subdivide_by_pixel(o, name, pixel_size):
    """Adaptive subdivision: smaller pixel_size means more triangles and more memory."""
    m = subdivide(o, name, 0, 2)
    m.use_adaptive_subdivision = True
    m.adaptive_pixel_size = pixel_size
    return m


def geometry_group(name):
    """Empty geometry-node group with one geometry input and output."""
    g = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    return g
