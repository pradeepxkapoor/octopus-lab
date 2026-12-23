"""The water surface from below, moving sunlight, the sun and the ambient light."""
import math

import bpy
from mathutils import Matrix, Vector

from .materials import finish, new_material
from .nodes import Nodes

SUN_TILT_X, SUN_TILT_Y = 24, 20         # degrees


def direction_to_sun(ctx):
    if ctx.shot == 's_umbrella':        # behind the animal, so the web glows
        return Vector((-0.66, 0.10, 0.74)).normalized()
    return (Matrix.Rotation(math.radians(SUN_TILT_Y), 3, 'Y')
            @ Matrix.Rotation(math.radians(SUN_TILT_X), 3, 'X')) @ Vector((0, 0, 1))


def add_surface(ctx):
    """A rippled mirror with a bright window overhead and glitter around the sun."""
    c = ctx.scatter_centre
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2, size=60, location=(c[0], c[1], 1.05))
    o = bpy.context.object
    o.name = 'Water surface'
    m, k = new_material('Water surface')
    time = k.clock(ctx.fps, 0.19)
    stretched = k.out(k.node('ShaderNodeMapping', {
        'Vector': k.position(), 'Scale': (1.0, 0.62, 1.0), 'Rotation': (0, 0, 0.5)}))
    waves = k.noise(stretched, 2.6, 2.0, 0.5, w=time) * 1.0 + k.noise(stretched, 9.0, 3.0, 0.5, w=time) * 0.25
    normal = k.bump(1.0, 0.085, waves)
    mirror = k.node('ShaderNodeBsdfAnisotropic', {'Color': (0.62, 0.92, 0.92, 1), 'Roughness': 0.03, 'Normal': normal})
    sky = k.node('ShaderNodeEmission', {'Color': (0.42, 0.85, 0.88, 1), 'Strength': 1.25})
    facing = k.out(k.node('ShaderNodeLayerWeight', {'Blend': 0.5, 'Normal': normal}), 'Facing')
    surface = k.mix_shaders(k.smooth(0.30, 0.42, facing), sky, mirror)

    incoming = k.out(k.node('ShaderNodeNewGeometry'), 'Incoming')
    towards_sun = k.vector('DOT_PRODUCT', incoming, tuple(-direction_to_sun(ctx)), output='Value')
    halo = towards_sun.maximum(0.0) ** 14.0
    glitter = k.smooth(0.40, 0.72, k.noise(stretched, 6.5, 3.0, 0.55, w=time))
    sun_glow = k.node('ShaderNodeEmission', {'Color': (0.80, 1.0, 0.93, 1), 'Strength': halo * (0.5 + glitter * 5.0)})
    total = k.node('ShaderNodeAddShader')
    k.link(surface, total.inputs[0])
    k.link(sun_glow, total.inputs[1])
    finish(ctx, k, total)
    o.data.materials.append(m)
    # only the camera and mirrors see it; it neither lights nor shades the scene
    for ray in ('shadow', 'diffuse', 'transmission', 'volume_scatter'):
        setattr(o, 'visible_' + ray, False)
    if ctx.shot == 's_top':             # this camera sits above the surface
        o.visible_camera = False


def add_caustics(ctx):
    """Sunlight focused by the ripples: a moving stencil that only shadow rays see."""
    c = ctx.scatter_centre
    bpy.ops.mesh.primitive_plane_add(size=60, location=(c[0], c[1], 1.0))
    o = bpy.context.object
    o.name = 'Caustics'
    m, k = new_material('Caustics')
    P = k.position()
    time = k.clock(ctx.fps, 0.115)
    warped = k.move(P, k.scale(k.noise_offset(P, 2.2, 2.0, w=time), 0.36))
    warped = k.move(warped, k.scale(k.noise_offset(P, 7.5, 2.0, w=time * 0.6), 0.105))
    sharpness = -52.0 if ctx.shot == 's_top' else -27.0

    def web(scale, offset):
        """Thin bright lines along cell borders."""
        cells = k.node('ShaderNodeTexVoronoi', {'Vector': warped, 'Scale': scale, 'W': time + offset},
                       voronoi_dimensions='4D', feature='DISTANCE_TO_EDGE')
        return (k.out(cells, 'Distance') * sharpness).exp()

    light = web(5.0, 0.0) * 1.30 + web(8.6, 9.0) * 0.72
    light = (0.24 if ctx.shot == 's_top' else 0.13) + light * (0.55 + k.noise(P, 1.3, 2.0) * 0.9)
    light = light.minimum(1.0)
    grey = k.out(k.node('ShaderNodeCombineColor', {0: light, 1: light, 2: light}))
    k.link(k.node('ShaderNodeBsdfTransparent', {'Color': grey}), k.node('ShaderNodeOutputMaterial').inputs[0])
    o.data.materials.append(m)
    for ray in ('camera', 'diffuse', 'glossy', 'transmission', 'volume_scatter'):
        setattr(o, 'visible_' + ray, False)


def add_sun(ctx):
    sun = ctx.add('Sun', bpy.data.lights.new('Sun', 'SUN'))
    sun.data.energy = 34.0
    sun.data.angle = math.radians(0.12 if ctx.shot == 's_top' else 0.40)
    sun.data.color = (1.0, 0.95, 0.82)
    sun.rotation_euler = (math.radians(SUN_TILT_X), math.radians(SUN_TILT_Y), 0)
    if ctx.shot == 's_umbrella':
        sun.rotation_mode = 'QUATERNION'
        sun.rotation_quaternion = direction_to_sun(ctx).to_track_quat('Z', 'Y')


def add_ambient(ctx):
    """Blue-green light from all sides. The camera sees the haze colour instead."""
    world = bpy.data.worlds.new('Water')
    ctx.scene.world = world
    k = Nodes(world.node_tree)
    world.node_tree.nodes.clear()
    _, _, z = k.xyz(k.out(k.node('ShaderNodeTexCoord'), 'Generated'))
    ambient = k.mix(k.smooth(-0.2, 0.9, z), (0.05, 0.12, 0.11), (0.42, 0.74, 0.74))
    seen = k.mix(k.smooth(-0.35, 0.55, z), ctx.haze_low, ctx.haze_high)
    ray = k.node('ShaderNodeLightPath')
    direct = k.out(ray, 'Is Camera Ray').maximum(k.out(ray, 'Is Glossy Ray'))
    lighting = k.node('ShaderNodeBackground', {'Color': ambient, 'Strength': 0.95})
    backdrop = k.node('ShaderNodeBackground', {'Color': seen, 'Strength': 1.0})
    k.link(k.mix_shaders(direct, lighting, backdrop), k.node('ShaderNodeOutputWorld').inputs[0])


def add_water(ctx):
    add_surface(ctx)
    add_caustics(ctx)
    add_sun(ctx)
    add_ambient(ctx)
