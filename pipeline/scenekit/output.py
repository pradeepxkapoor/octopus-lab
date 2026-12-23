"""Render settings, rendering frames and saving a .blend file."""
import os
import time

import bpy

from frames import is_complete

GPU_BACKENDS = ('OPTIX', 'CUDA', 'HIP', 'METAL', 'ONEAPI')


def parse_frames(text, total, step=1):
    """'7' one frame, '1,5,9' a list, '1-12' a range, '' everything."""
    if ',' in text:
        return [int(x) for x in text.split(',')]
    if '-' in text:
        first, last = text.split('-')
        return list(range(int(first), int(last) + 1, step))
    if text:
        return [int(text)]
    return list(range(1, total + 1, step))


def moves_in(text):
    """Motion blur is for sequences: a range or a whole shot, not single frames or lists."""
    return not text or '-' in text


def use_gpu(cycles, only=None):
    """Pick the first GPU backend that has a device. Falls back to the CPU.

    ``only`` keeps the devices whose name contains that text.
    """
    preferences = bpy.context.preferences.addons['cycles'].preferences
    for backend in GPU_BACKENDS:
        try:
            preferences.compute_device_type = backend
        except TypeError:                               # not built into this Blender
            continue
        preferences.get_devices()
        chosen = [d for d in preferences.devices
                  if d.type == backend and (only is None or only.lower() in d.name.lower())]
        if chosen:
            for d in preferences.devices:
                d.use = d in chosen
            cycles.device = 'GPU'
            print('DEVICE', backend, [d.name for d in chosen])
            return
    cycles.device = 'CPU'
    print('DEVICE CPU: no matching GPU found, this will be slow')


def add_saturation(scene):
    """A light finishing touch in the compositor."""
    g = bpy.data.node_groups.new('Finish', 'CompositorNodeTree')
    g.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    layers = g.nodes.new('CompositorNodeRLayers')
    saturate = g.nodes.new('CompositorNodeHueSat')
    out = g.nodes.new('NodeGroupOutput')
    [s for s in saturate.inputs if s.name == 'Saturation'][0].default_value = 1.13
    g.links.new(layers.outputs['Image'], saturate.inputs['Image'])
    g.links.new(saturate.outputs[0], out.inputs[0])
    scene.compositing_node_group = g


def set_up_photoreal(ctx, args):
    scene = ctx.scene
    scene.render.engine = 'CYCLES'
    cycles = scene.cycles
    cycles.samples = args.samples
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.02
    cycles.use_denoising = True
    cycles.denoiser = 'OPENIMAGEDENOISE'
    cycles.max_bounces = 8
    cycles.diffuse_bounces = 3
    cycles.glossy_bounces = 3
    cycles.transparent_max_bounces = 8
    cycles.volume_bounces = 1
    cycles.caustics_reflective = False
    cycles.caustics_refractive = False
    cycles.sample_clamp_indirect = 6
    cycles.max_subdivisions = 4 if ctx.shot == 's_eye' else 6
    cycles.offscreen_dicing_scale = 12.0
    scene.render.use_motion_blur = ctx.frames > 1 and moves_in(args.frames)
    scene.render.motion_blur_shutter = 0.45
    scene.render.use_persistent_data = False
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Punchy'
    scene.view_settings.exposure = args.ev
    add_saturation(scene)
    for m in bpy.data.materials:            # the haze is seen by the camera only, it is no light source
        m.cycles.emission_sampling = 'NONE'
    use_gpu(cycles, args.device)


def set_up_clay(scene):
    scene.render.engine = 'BLENDER_WORKBENCH'
    shading = scene.display.shading
    shading.light = 'STUDIO'
    shading.color_type = 'VERTEX'
    shading.show_cavity = True
    shading.cavity_type = 'BOTH'
    shading.show_shadows = True
    shading.shadow_intensity = 0.45
    shading.background_type = 'VIEWPORT'
    shading.background_color = (0.075, 0.20, 0.23)
    scene.display.light_direction = (0.35, 0.25, 0.9)
    scene.display.render_aa = '8'
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.exposure = 0.75


def set_up_render(ctx, args):
    width, height = map(int, args.res.split('x'))
    ctx.scene.render.resolution_x = width
    ctx.scene.render.resolution_y = height
    ctx.scene.render.image_settings.file_format = 'PNG'
    if ctx.look:
        set_up_photoreal(ctx, args)
    else:
        set_up_clay(ctx.scene)


# ------------------------------------------------------------------ saving
def relative_path(path, folder):
    """'//'-style Blender path. Stays absolute if the file is on another drive."""
    path = bpy.path.abspath(path)
    try:
        return '//' + os.path.relpath(path, folder).replace(os.sep, '/')
    except ValueError:
        print('WARNING on another drive, the path stays absolute:', path)
        return path


def make_paths_relative(folder):
    """Every point cache, volume and image, so the .blend can move together with its caches."""
    for o in bpy.data.objects:
        for m in o.modifiers:
            if m.type == 'MESH_CACHE':
                m.filepath = relative_path(m.filepath, folder)
    for item in list(bpy.data.volumes) + list(bpy.data.images):
        if item.filepath:
            item.filepath = relative_path(item.filepath, folder)
        for packed in getattr(item, 'packed_files', ()):        # a second copy of the path
            packed.filepath = item.filepath


def save_blend(path):
    """Save with textures packed inside. The caches stay outside, next to the file."""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.file.pack_all()
    # relative paths only work once the file has a place on disk, so save twice
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
    make_paths_relative(os.path.dirname(path))
    bpy.ops.wm.save_mainfile(compress=True)
    print('SAVED', path)


# ------------------------------------------------------------------ rendering
def render_frames(ctx, args):
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    for f in parse_frames(args.frames, ctx.frames, args.step):
        path = os.path.join(out, f'{ctx.shot}_{f:04d}.png')
        if args.resume and is_complete(path):
            continue
        start = time.time()
        ctx.scene.frame_set(f)
        ctx.scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print(f'FRAME {f} {time.time() - start:.1f}s', flush=True)
