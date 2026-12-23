"""Write a text fingerprint of the open Blender scene, to compare before and after a refactor.

    blender -b --factory-startup --python pipeline/scene.py --python tests/scene_fingerprint.py \
        -- --cache build/eye --geo build/geo.npz --shot s_eye --fingerprint before.txt

It covers objects, meshes and their attributes, modifiers, keyframes, drivers,
node graphs, lights, cameras and render settings. Node graphs are followed
back from their output node, so node names and creation order do not matter.
Folders are left out of file paths.
"""
import hashlib
import os
import sys

import bpy
import numpy as np

SKIP = {'name', 'name_full', 'location_absolute', 'select', 'is_active', 'show_expanded', 'session_uid',
        'active_index', 'width', 'height', 'dimensions', 'execution_time', 'persistent_uid'}


def digest(text):
    return hashlib.sha1(text if isinstance(text, bytes) else text.encode()).hexdigest()[:16]


def simple(value):
    """Plain, comparable form of a property value, or None if it is not simple."""
    if isinstance(value, (bool, int, str)) or value is None:
        return repr(os.path.basename(value.replace('\\', '/')) if isinstance(value, str) else value)
    if isinstance(value, float):
        return f'{value:.9g}'
    if isinstance(value, bpy.types.ID):
        return f'<{type(value).__name__} {value.name}>'
    if isinstance(value, set):
        return repr(sorted(value))
    try:
        return '(' + ','.join(simple(v) for v in value) + ')'
    except TypeError:
        return None


def properties(item, skip=()):
    """All simple, writable properties of any Blender item."""
    out = []
    for prop in item.bl_rna.properties:
        name = prop.identifier
        if prop.is_readonly or name in SKIP or name in skip or prop.type == 'COLLECTION':
            continue
        try:
            text = simple(getattr(item, name))
        except Exception:
            continue
        if text is not None:
            out.append(f'{name}={text}')
    return ' '.join(sorted(out))


def action_curves(action):
    curves = []
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                curves += list(bag.fcurves)
    return curves


def animation(item):
    """[(data path, digest of keys or driver)] for one data-block."""
    data = item.animation_data
    if not data:
        return []
    out = []
    for c in action_curves(data.action) if data.action else []:
        keys = np.empty(len(c.keyframe_points) * 2, np.float32)
        c.keyframe_points.foreach_get('co', keys)
        kinds = {k.interpolation for k in c.keyframe_points}
        out.append((f'{c.data_path}[{c.array_index}]', digest(keys.tobytes() + repr(sorted(kinds)).encode())))
    for c in data.drivers:
        out.append((f'{c.data_path}[{c.array_index}]', 'driver ' + c.driver.expression))
    return sorted(out)


def graph(tree):
    """Digest of a node graph, followed back from its output nodes."""
    moves = {}
    for path, keys in animation(tree):
        for node in tree.nodes:
            head = f'nodes["{node.name}"]'
            if path.startswith(head):
                moves.setdefault(node.name, []).append(path[len(head):] + keys)
    memo = {}

    def visit(node):
        if node.name not in memo:
            parts = [node.bl_idname, properties(node, ('location', 'label', 'parent', 'color', 'use_custom_color', 'hide', 'node_tree', 'location_x', 'show_options', 'show_preview', 'show_texture', 'warning_propagation'))]
            if getattr(node, 'node_tree', None):
                parts.append('tree ' + graph(node.node_tree))
            parts += moves.get(node.name, [])
            for s in node.inputs:
                if s.is_linked:
                    for link in s.links:
                        index = list(link.from_node.outputs).index(link.from_socket)
                        parts.append(f'{s.identifier}<-{index}:{visit(link.from_node)}')
                elif hasattr(s, 'default_value'):
                    parts.append(f'{s.identifier}={simple(s.default_value)}')
            if node.bl_idname in ('ShaderNodeValue', 'ShaderNodeRGB') and node.name not in moves:
                parts.append(simple(node.outputs[0].default_value))
            memo[node.name] = digest('|'.join(parts))
        return memo[node.name]

    ends = [n for n in tree.nodes if 'Output' in n.bl_idname]
    return digest(' '.join(sorted(visit(n) for n in ends)))


def mesh(me):
    lines = []
    def block(items, name, count, kind):
        a = np.empty(count, kind)
        items.foreach_get(name, a)
        return digest(a.tobytes())
    lines.append(f'verts {len(me.vertices)} ' + block(me.vertices, 'co', len(me.vertices) * 3, np.float32))
    lines.append(f'loops {len(me.loops)} ' + block(me.loops, 'vertex_index', len(me.loops), np.int32))
    lines.append(f'polys {len(me.polygons)} ' + block(me.polygons, 'loop_start', len(me.polygons), np.int32))
    for a in me.attributes:
        field, width = {'FLOAT': ('value', 1), 'INT': ('value', 1), 'BOOLEAN': ('value', 1), 'FLOAT_VECTOR': ('vector', 3),
                        'FLOAT_COLOR': ('color', 4), 'FLOAT2': ('vector', 2), 'BYTE_COLOR': ('color', 4)}.get(a.data_type, (None, 0))
        if field and not a.name.startswith('.'):
            lines.append(f'attribute {a.name} {a.data_type} {a.domain} ' + block(a.data, field, len(a.data) * width, bool if a.data_type == 'BOOLEAN' else (np.int32 if a.data_type == 'INT' else np.float32)))
    lines.append(f'active colour {me.color_attributes.active_color_name} {me.color_attributes.render_color_index}')
    return lines


def fingerprint():
    bpy.context.view_layer.update()
    out = []
    for o in sorted(bpy.data.objects, key=lambda o: o.name):
        out.append(f'OBJECT {o.name} {digest(properties(o))} collections {sorted(c.name for c in o.users_collection)}')
        out.append('  ' + ' '.join(f'{v:.7g}' for row in o.matrix_basis for v in row))
        for m in o.modifiers:
            out.append(f'  modifier {m.name} {m.type} {properties(m)}' + (' graph ' + graph(m.node_group) if m.type == 'NODES' else ''))
        for c in o.constraints:
            out.append(f'  constraint {c.type} {properties(c)}')
        out += [f'  animation {p} {k}' for p, k in animation(o)]
    for me in sorted(bpy.data.meshes, key=lambda m: m.name):
        if me.users:
            out.append(f'MESH {me.name} materials {[m.name if m else None for m in me.materials]}')
            out += ['  ' + line for line in mesh(me)]
    for kind in ('materials', 'worlds', 'lights', 'cameras', 'volumes', 'images'):
        for d in sorted(getattr(bpy.data, kind), key=lambda d: d.name):
            if d.users:
                out.append(f'{kind.upper()} {d.name} {properties(d)}' + (' graph ' + graph(d.node_tree) if getattr(d, 'node_tree', None) else ''))
                for extra in ('dof', 'cycles'):
                    if hasattr(d, extra):
                        out.append(f'  {extra} {properties(getattr(d, extra))}')
    sc = bpy.context.scene
    for name, item in (('scene', sc), ('render', sc.render), ('image', sc.render.image_settings), ('view', sc.view_settings), ('cycles', sc.cycles), ('shading', sc.display.shading), ('display', sc.display)):
        out.append(f'SCENE {name} {properties(item)}')
    if sc.compositing_node_group:
        out.append('SCENE compositor ' + graph(sc.compositing_node_group))
    return out


if __name__ == '__main__':
    target = sys.argv[sys.argv.index('--fingerprint') + 1]
    lines = fingerprint()
    with open(target, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    print('FINGERPRINT', target, len(lines), 'lines', digest('\n'.join(lines)))
