"""All photoreal materials, and the flat colours of the clay look.

The skin works in "rest space": the attribute ``rest`` holds each vertex's
position in the resting body, in millimetres, so patterns stick to the skin
while the animal moves.
"""
import os

import bpy

from .nodes import Nodes


# ------------------------------------------------------------------ shared
def haze_group(ctx):
    """Water: exponential haze along the viewing ray, brighter towards the surface.

    Only camera and mirror rays see it. Extinction is grey, the in-scatter is coloured.
    """
    g = bpy.data.node_groups.new('WaterHaze', 'ShaderNodeTree')
    g.interface.new_socket('Shader', in_out='INPUT', socket_type='NodeSocketShader')
    g.interface.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    k = Nodes(g)
    group_in = k.node('NodeGroupInput')
    group_out = k.node('NodeGroupOutput')
    ray = k.node('ShaderNodeLightPath')
    seen = k.out(ray, 'Is Camera Ray').maximum(k.out(ray, 'Is Glossy Ray'))
    distance = (k.out(ray, 'Ray Length') - 0.55).maximum(0.0)
    amount = (1.0 - (distance * -ctx.haze_density).exp()) * seen
    _, _, z = k.xyz(k.out(k.node('ShaderNodeNewGeometry'), 'Incoming'))
    colour = k.mix(k.smooth(0.35, -0.55, z), ctx.haze_low, ctx.haze_high)
    glow = k.node('ShaderNodeEmission', {'Color': colour, 'Strength': 1.0})
    k.link(k.mix_shaders(amount, group_in, glow), group_out.inputs[0])
    return g


def new_material(name):
    """Empty node material and its node builder."""
    m = bpy.data.materials.new(name)
    if not m.node_tree:
        m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, Nodes(m.node_tree)


def finish(ctx, k, shader, displacement=None):
    """Send a shader through the haze to the material output."""
    out = k.node('ShaderNodeOutputMaterial')
    haze = k.node('ShaderNodeGroup')
    haze.node_tree = ctx.haze
    k.link(shader, haze.inputs[0])
    k.link(haze, out.inputs['Surface'])
    if displacement is not None:
        k.link(displacement, out.inputs['Displacement'])


def flat(name, colour):
    """Plain colour for the clay look."""
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*colour, 1)
    return m


def texture(k, path, vector, colour_space):
    image = bpy.data.images.load(path, check_existing=True)
    image.colorspace_settings.name = colour_space
    return k.node('ShaderNodeTexImage', {'Vector': vector}, image=image, projection='FLAT')


def find_texture(ctx, asset, keyword):
    """First image of an asset whose file name contains the keyword."""
    folder = ctx.asset_folder(asset)
    for base, _, names in sorted(os.walk(folder)):
        for name in sorted(names):
            if name.lower().endswith(('.jpg', '.png', '.webp')) and keyword in name.lower():
                return os.path.join(base, name)
    raise FileNotFoundError(f'no {keyword} texture in {folder}')


# ------------------------------------------------------------------ octopus skin
class SkinPattern:
    """The skin network: raised cells with dark grooves, coarse on the mantle, fine elsewhere."""

    def __init__(self, k):
        P = self.P = k.attribute('rest', 'Vector')
        for name in ('mantle', 'armish', 'dorsal', 'eye', 'inner', 'along', 'web'):
            setattr(self, name, k.attribute(name))

        # push the pattern out of shape at three sizes so no cell looks computed
        warped = k.move(P, k.scale(k.noise_offset(P, 1 / 11, 2.0), 6.0))
        warped = k.move(warped, k.scale(k.noise_offset(P, 1 / 3.2, 2.0), 1.9))
        self.warped = warped = k.move(warped, k.scale(k.noise_offset(P, 1 / 1.1, 2.0), 0.75))

        fine_scale, coarse_scale = 1 / 2.7, 1 / 4.7
        edge_fine = k.out(k.voronoi(warped, fine_scale, 'DISTANCE_TO_EDGE'))
        edge_coarse = k.out(k.voronoi(warped, coarse_scale, 'DISTANCE_TO_EDGE'))
        _, (self.random_fine, _, _) = k.cells(warped, fine_scale)
        _, (random_coarse, _, _) = k.cells(warped, coarse_scale)

        def soft_distance(scale):
            node = k.node('ShaderNodeTexVoronoi', {
                'Vector': warped, 'Scale': scale, 'Smoothness': 0.22, 'Randomness': 0.92},
                voronoi_dimensions='3D', feature='SMOOTH_F1')
            return k.out(node, 'Distance')

        self.coarse = coarse = k.smooth(0.25, 0.75, self.mantle + (k.noise(P, 1 / 16, 2.0) - 0.5) * 0.6)
        edge = k.lerp(coarse, edge_fine, edge_coarse)
        self.random = k.lerp(coarse, self.random_fine, random_coarse)
        distance = k.lerp(coarse, soft_distance(fine_scale), soft_distance(coarse_scale))
        ball = (1.0 - (distance * 1.45) ** 2.0).maximum(0.0).sqrt()             # rounded bump
        self.dome = ball * 0.72 + k.smooth(0.0, 0.30, edge) * 0.28
        self.groove = k.smooth(0.0, 0.16, edge * (0.55 + ball * 0.6))
        self.tip = k.smooth(0.30, 0.88, ball)

        self.big = k.noise(P, 1 / 46, 2.0, 0.5)
        self.mid = k.noise(P, 1 / 15, 3.0, 0.6)
        self.fine = k.noise(P, 1 / 2.4, 4.0, 0.65)
        self.micro = k.noise(P, 1 / 0.7, 3.0, 0.6)
        # upper: 1 on the patterned upper skin, 0 on the smooth flank and sucker side
        self.upper = k.smooth(0.30, 0.72, self.dorsal + (k.noise(P, 1 / 9, 3.0) - 0.5) * 0.55)


def red_skin_colour(k, s):
    """The usual red, mottled skin."""
    pale = s.big * 0.62 + s.mid * 0.46 + (s.random - 0.5) * 0.34
    pale = pale + (s.fine - 0.5) * 0.25
    s.pale = pale = k.smooth(0.47, 0.80, pale - s.mantle * 0.045)
    red = k.mix(s.random, (0.185, 0.017, 0.010), (0.35, 0.046, 0.022))
    cream = k.mix(s.random, (0.54, 0.20, 0.115), (0.80, 0.48, 0.345))
    upper = k.mix(pale * (0.22 + s.tip * 0.78), red, cream)
    upper = k.mix((s.tip * (1.0 - pale)) * 0.30, upper, (0.52, 0.12, 0.045))
    upper = k.mix((1.0 - s.groove) * 0.80, upper, (0.085, 0.008, 0.004))

    # vivid smooth flank and sucker side, with pale dots
    distance, (_, pick, _) = k.cells(s.warped, 1 / 5.2)
    dot = k.smooth(0.20, 0.09, distance) * k.smooth(0.45, 0.60, pick)
    lower = k.mix(k.smooth(0.35, 0.68, s.mid * 0.7 + s.fine * 0.3), (0.29, 0.024, 0.010), (0.50, 0.082, 0.032))
    lower = k.mix(dot * 0.55, lower, (0.78, 0.38, 0.21))
    lower = k.mix(s.web * 0.45, lower, (0.50, 0.14, 0.065))
    c = k.mix(s.upper, lower, upper)

    # large dark blotches and white flecks
    blotch = k.smooth(0.60, 0.74, k.noise(s.P, 1 / 33, 3.0, 0.55, w=3.7))
    c = k.mix((blotch * s.upper) * 0.62, c, (0.085, 0.012, 0.010))
    distance, (pick, _, _) = k.cells(s.warped, 1 / 15)
    fleck = k.smooth(0.19, 0.04, distance + (s.fine - 0.5) * 0.10) * k.smooth(0.66, 0.74, pick)
    fleck = (fleck * s.upper) * (0.35 + s.tip * 0.65)
    c = k.mix(fleck * 0.72, c, (0.84, 0.66, 0.52))

    # eye mounds: smooth brown-orange. Collar and siphon: warm bare flesh with freckles.
    c = k.mix(s.eye * 0.78, c, k.mix(s.mid, (0.22, 0.045, 0.022), (0.44, 0.140, 0.075)))
    c = k.mix(s.inner * 0.94, c, k.mix(s.mid, (0.44, 0.085, 0.034), (0.70, 0.27, 0.135)))
    freckle = (k.smooth(0.34, 0.16, k.out(k.voronoi(s.P, 1 / 1.7), 'Distance')) * k.smooth(0.40, 0.62, s.mid))
    c = k.mix((s.inner.maximum(s.eye * 0.8) * freckle) * 0.55, c, (0.26, 0.030, 0.008))
    c = k.mix(k.smooth(0.55, 1.0, s.along) * 0.30, c, (0.58, 0.19, 0.09))       # paler arm tips
    return mouth_colour(k, s, c)


def mouth_colour(k, s, c):
    """Pale lips and a dark throat on the underside."""
    x, y, z = k.xyz(s.P)
    r = (x * x + y * y).sqrt()
    below = k.smooth(-8.0, -12.0, z)
    c = k.mix((k.smooth(34.0, 14.0, r) * below) * 0.55, c, (0.50, 0.19, 0.12))
    c = k.mix((k.smooth(17.0, 13.0, r) * below) * 0.85, c, k.mix(s.fine, (0.52, 0.24, 0.17), (0.78, 0.50, 0.40)))
    return k.mix(k.smooth(8.6, 6.2, r) * below, c, (0.030, 0.010, 0.007))


def pale_skin_colour(k, s):
    """The camouflaged state: sand and brown, with closed pigment cells."""
    c = k.mix(s.tip * (0.22 + s.pale * 0.62), k.mix(s.random, (0.235, 0.165, 0.105), (0.41, 0.31, 0.21)),
              (0.60, 0.50, 0.375))
    c = k.mix(k.smooth(0.64, 0.78, s.random_fine) * 0.60, c,
              k.mix(s.fine, (0.13, 0.072, 0.038), (0.25, 0.15, 0.085)))
    c = k.mix((1.0 - s.groove) * 0.50, c, (0.145, 0.090, 0.055))
    c = k.mix(k.smooth(0.46, 0.60, s.big * 0.6 + s.mid * 0.4) * 0.66, c,
              k.mix(s.random, (0.17, 0.105, 0.058), (0.30, 0.20, 0.12)))
    c = k.mix(s.upper, k.mix(k.smooth(0.35, 0.68, s.mid), (0.45, 0.31, 0.23), (0.62, 0.49, 0.39)), c)
    c = k.mix(s.eye * 0.70, c, k.mix(s.mid, (0.24, 0.155, 0.095), (0.46, 0.335, 0.23)))
    c = k.mix(s.inner * 0.9, c, k.mix(s.mid, (0.42, 0.26, 0.185), (0.60, 0.43, 0.33)))
    distance, (pick, tone, _) = k.cells(s.P, 1 / 0.78)
    pigment = k.smooth(0.36, 0.20, distance) * k.smooth(0.15, 0.40, pick)
    return k.mix(pigment * 0.70, c, k.mix(tone, (0.17, 0.045, 0.020), (0.34, 0.165, 0.055)))


def add_colour_change(ctx, k, s, red):
    """Pale until the wave from the eyes arrives, then red; spikes follow a little later.

    Sets s.turned (0 pale, 1 red) and s.spike (height of the skin spikes, 0..1).
    """
    wave = k.attribute('wave')
    s.turned = k.smooth(0.0, 0.17, k.keyed_value(ctx.anim['front']) * 1.18 - wave)
    risen = k.smooth(0.0, 0.26, k.keyed_value(ctx.anim['spike']) * 1.27 - wave)
    to_spike = k.vector('LENGTH', k.attribute('po', 'Vector'), output='Value')
    cone = (1.0 - (to_spike + (s.fine - 0.5) * 1.1) / k.attribute('pr')).maximum(0.0) ** 1.40
    s.spike = cone * risen
    # each cell opens in its own moment
    opened = (s.turned * 1.7 - s.random * 0.7).maximum(0.0).minimum(1.0)
    c = k.mix(opened, pale_skin_colour(k, s), red)
    return k.mix(s.spike * 0.42, c, (0.80, 0.47, 0.31))


def skin_relief(k, s, changes):
    """Displacement height in millimetres."""
    smooth = (1.0 - s.eye * 0.80) * (1.0 - s.inner * 0.95)
    taper = k.smooth(1.0, 0.25, s.along, 0.25, 1.0)
    amount = (k.lerp(s.coarse, 0.66, 1.45) * k.lerp(s.upper, 0.10, 1.0)) * (smooth * taper)
    if changes:
        amount = amount * k.lerp(s.turned, 0.40, 1.0)
    h = (s.dome - 0.5) * amount

    # scattered permanent papillae
    distance, (_, _, pick) = k.cells(s.warped, 1 / 19)
    papilla = k.smooth(0.24, 0.0, distance) ** 1.4 * k.smooth(0.45, 0.8, pick)
    papilla = (papilla * s.upper) * (smooth * ((1.0 - s.armish * 0.75) * 2.6))
    if changes:
        papilla = papilla * s.turned
    h = h + papilla
    h = h + ((s.mid - 0.5) * 1.8) * (k.lerp(s.upper, 0.35, 1.0) * (taper * smooth))
    h = h + (s.fine - 0.5) * (0.55 * taper)
    if changes:
        h = h * (1.0 - s.spike * 0.5) + s.spike * k.attribute('ph')
    return h


def skin_material(ctx):
    m, k = new_material('Octopus skin')
    m.displacement_method = 'BOTH'
    s = SkinPattern(k)
    colour = red_skin_colour(k, s)
    if ctx.changes_skin:
        colour = add_colour_change(ctx, k, s, colour)
    relief = skin_relief(k, s, ctx.changes_skin)

    roughness = k.lerp(s.upper, 0.27, k.lerp(s.dome, 0.55, 0.33))
    shader = k.principled(
        Base_Color=colour, Roughness=roughness, Specular_IOR_Level=0.55,
        Normal=k.bump(0.5, 0.00035, s.micro + s.fine * 0.6),
        Subsurface_Weight=0.20, Subsurface_Radius=(1.0, 0.24, 0.10), Subsurface_Scale=0.0042)
    if ctx.shot == 's_umbrella':                    # the thin web glows against the light
        thin = (s.web * 1.0).minimum(1.0)
        k.set(shader, 'Subsurface Weight', k.lerp(thin, 0.20, 0.66))
        k.set(shader, 'Subsurface Scale', k.lerp(thin, 0.0042, 0.0095))
    if ctx.changes_skin:
        k.set(shader, 'Subsurface Radius', k.mix(s.turned, (0.62, 0.40, 0.27), (1.0, 0.24, 0.10)))
        k.set(shader, 'Roughness', k.lerp(s.turned, k.lerp(s.upper, 0.24, k.lerp(s.dome, 0.44, 0.27)), roughness))
    if ctx.shot == 's_eye':
        k.set(shader, 'Subsurface Scale', 0.0026)
    finish(ctx, k, shader, k.displacement(relief * 0.001))
    return m


# ------------------------------------------------------------------ suckers and eyes
def sucker_material(ctx):
    """Colour by ``prof``: 0 at the base, 0.5 at the rim, 1 deep in the centre."""
    m, k = new_material('Suckers')
    m.displacement_method = 'BUMP'
    prof = k.attribute('prof')
    along = k.attribute('along', kind='INSTANCER')
    random = k.out(k.node('ShaderNodeObjectInfo'), 'Random')
    place = k.out(k.node('ShaderNodeTexCoord'), 'Object')
    noise = k.noise(place, 5.0, 3.0, w=random * 40.0)

    face = k.mix(noise, (0.70, 0.36, 0.28), (0.86, 0.62, 0.54))
    face = k.mix(random * 0.45, face, (0.66, 0.40, 0.46))
    stalk = k.mix(noise, (0.40, 0.045, 0.012), (0.60, 0.13, 0.042))
    c = k.mix(k.smooth(0.30, 0.47, prof + (noise - 0.5) * 0.10), stalk,
              k.mix(k.smooth(0.56, 0.70, prof) * 0.55, face, (0.72, 0.34, 0.27)))
    c = k.mix(k.smooth(0.70, 0.86, prof), c, (0.44, 0.15, 0.11))
    c = k.mix(k.smooth(0.88, 1.0, prof), c, (0.10, 0.020, 0.016))
    c = k.mix(k.smooth(0.5, 1.0, along) * 0.35, c, (0.60, 0.24, 0.15))
    if ctx.changes_skin:
        turned = k.smooth(0.0, 0.17, k.keyed_value(ctx.anim['front']) * 1.18 - k.attribute('wave', kind='INSTANCER'))
        pale = k.mix(k.smooth(0.30, 0.47, prof), (0.44, 0.31, 0.225),
                     k.mix(noise, (0.62, 0.48, 0.40), (0.78, 0.67, 0.58)))
        pale = k.mix(k.smooth(0.74, 0.95, prof), pale, (0.30, 0.17, 0.12))
        c = k.mix(turned, pale, c)

    x, y, _ = k.xyz(place)
    ribs = (k.math('ARCTAN2', y, x) * 26.0).sin() * (k.smooth(0.50, 0.58, prof) * k.smooth(0.78, 0.68, prof))
    shader = k.principled(
        Base_Color=c, Roughness=0.30, Specular_IOR_Level=0.45, Normal=k.bump(0.35, 0.0006, ribs * 0.5 + noise),
        Subsurface_Weight=0.35, Subsurface_Radius=(1.0, 0.42, 0.30), Subsurface_Scale=0.0035)
    finish(ctx, k, shader)
    return m


def eye_material(ctx):
    """Horizontal bar pupil in a streaky golden iris."""
    m, k = new_material('Eye')
    place = k.out(k.node('ShaderNodeTexCoord'), 'Object')
    x, y, _ = k.xyz(k.scale(place, 1 / 0.0132))
    wavy = y + (x * 7.0).sin() * 0.012
    wavy = wavy - (x * x) * -0.10
    beyond = (abs(x) - 0.47).maximum(0.0)
    to_bar = (beyond * beyond + wavy * wavy).sqrt()
    pupil = k.smooth(0.118, 0.090, to_bar)
    halo = k.smooth(0.24, 0.10, to_bar)
    radius = (x * x + y * y).sqrt()

    stretched = k.out(k.node('ShaderNodeCombineXYZ', {0: x * 5.0, 1: y * 13.0, 2: 0.0}))
    streaks = k.noise(stretched, 1.6, 5.0, 0.7)
    grain = k.noise(place, 1500.0, 3.0, 0.6)
    iris = k.mix(k.smooth(0.3, 0.7, streaks), (0.40, 0.095, 0.014), (0.82, 0.34, 0.075))
    iris = k.mix(k.smooth(0.5, 0.72, grain) * 0.5, iris, (0.20, 0.045, 0.018))
    iris = k.mix(halo * 0.45, iris, (0.90, 0.52, 0.20))
    c = k.mix(k.smooth(0.66, 0.84, radius), iris, (0.13, 0.035, 0.022))
    c = k.mix(pupil, c, (0.001, 0.001, 0.001))
    shader = k.principled(
        Base_Color=c, Roughness=0.35, Metallic=(1.0 - pupil) * 0.25, Normal=k.bump(0.25, 0.0003, streaks),
        Specular_IOR_Level=0.18, Coat_Weight=0.38 if ctx.shot == 's_eye' else 0.22,
        Coat_Roughness=0.04, Coat_IOR=1.45)
    finish(ctx, k, shader)
    return m


# ------------------------------------------------------------------ seabed
def sand_material(ctx):
    """Two rotated copies of the scanned sand, blended, with algae film and grains."""
    m, k = new_material('Sand')
    m.displacement_method = 'BOTH'
    P = k.position()
    first = k.move(k.scale(P, 1 / 1.15), k.scale(k.noise(P, 1.4, 2.0, colour=True), 0.16))
    second = k.out(k.node('ShaderNodeMapping', {
        'Vector': first, 'Rotation': (0, 0, 1.1), 'Location': (0.37, 0.61, 0), 'Scale': (0.83, 0.83, 0.83)}))
    blend = k.smooth(0.42, 0.58, k.noise(P, 2.3, 3.0))
    colour = find_texture(ctx, 'ground049b', 'color')
    height = find_texture(ctx, 'ground049b', 'height')
    c = k.mix(blend, *[k.out(texture(k, colour, v, 'sRGB')) for v in (first, second)])
    scanned = k.lerp(blend, *[k.out(texture(k, height, v, 'Non-Color')) for v in (first, second)])

    large = k.noise(P, 5.0, 5.0, 0.6)
    medium = k.noise(P, 26.0, 5.0, 0.65)
    grain = k.noise(P, 420.0, 3.0, 0.7)
    sand = k.mix(medium, (0.22, 0.165, 0.10), (0.46, 0.37, 0.25))
    c = k.mix(0.50, k.mix(0.35, c, (0.12, 0.09, 0.05)), sand)
    c = k.mix(k.smooth(0.50, 0.70, large) * 0.70, c,                                    # algae film
              k.mix(medium, (0.10, 0.072, 0.030), (0.24, 0.165, 0.070)))
    c = k.mix(k.smooth(0.58, 0.72, grain) * 0.45, c, (0.74, 0.68, 0.57))
    c = k.mix(k.smooth(0.44, 0.30, grain) * 0.5, c, (0.07, 0.05, 0.03))
    ripples = k.noise(P, 85.0, 4.0, 0.7)
    h = (((scanned - 0.5) * 0.016 + (large - 0.5) * 0.007)
         + (((medium - 0.5) * 0.011 + (ripples - 0.5) * 0.0045) + (grain - 0.5) * 0.0016))
    shader = k.principled(Base_Color=c, Roughness=0.9, Specular_IOR_Level=0.15)
    finish(ctx, k, shader, k.displacement(h))
    return m


def reach_rock_material(ctx):
    """The rock in the reach shot: scanned stone, algae film, pink crust and pits."""
    m, k = new_material('Reach rock')
    m.displacement_method = 'BOTH'
    P = k.position()

    def boxed(keyword, colour_space, size):
        node = texture(k, find_texture(ctx, 'rock-boulder-dry', keyword), k.scale(P, 1 / size), colour_space)
        node.projection = 'BOX'
        node.projection_blend = 0.35
        return k.out(node)

    stone = boxed('color', 'sRGB', 0.62)
    scanned = boxed('height', 'Non-Color', 0.62)
    large = k.noise(P, 11.0, 5.0, 0.6)
    medium = k.noise(P, 48.0, 4.0, 0.65)
    grain = k.noise(P, 260.0, 3.0, 0.7)
    c = k.mix(1.0, stone, (0.40, 0.37, 0.32), 'MULTIPLY')
    c = k.mix(k.smooth(0.36, 0.60, large) * 0.80, c,                                    # algae film
              k.mix(medium, (0.040, 0.036, 0.014), (0.165, 0.130, 0.052)))
    crust = k.smooth(0.57, 0.64, k.noise(P, 7.0, 3.0, 0.5, w=4.2) + (medium - 0.5) * 0.16) * 0.70
    c = k.mix(crust, c, k.mix(grain, (0.15, 0.048, 0.062), (0.32, 0.140, 0.150)))       # pink coralline crust
    c = k.mix(k.smooth(0.58, 0.72, grain) * 0.40, c, (0.42, 0.36, 0.27))
    pits = k.out(k.voronoi(k.move(P, k.scale(k.noise(P, 30.0, 2.0, colour=True), 0.02)), 62.0), 'Distance')
    bump = k.bump(0.9, 0.010, scanned + (k.smooth(0.0, 0.42, pits) * 0.35 + medium * 0.6))
    c = k.mix(k.smooth(0.26, 0.08, pits) * 0.55, c, (0.030, 0.024, 0.014))
    h = (scanned - 0.62) * 0.0095 + ((medium - 0.55) * 0.0022 + (grain - 0.5) * 0.0006)
    shader = k.principled(Base_Color=c, Roughness=0.82, Specular_IOR_Level=0.25, Normal=bump)
    finish(ctx, k, shader, k.displacement(h))
    return m


def grains_material(ctx):
    m, k = new_material('Sand grains')
    random = k.out(k.node('ShaderNodeNewGeometry'), 'Random Per Island')
    solid = k.principled(Base_Color=k.mix(random, (0.26, 0.19, 0.115), (0.74, 0.63, 0.47)), Roughness=0.7)
    translucent = k.node('ShaderNodeBsdfTranslucent', {'Color': (0.55, 0.45, 0.32, 1)})
    finish(ctx, k, k.mix_shaders(0.35, solid, translucent))
    return m


def silt_material():
    m, k = new_material('Silt')
    volume = k.node('ShaderNodeVolumePrincipled')
    volume.inputs['Color'].default_value = (0.80, 0.70, 0.53, 1)
    volume.inputs['Density Attribute'].default_value = ''
    volume.inputs['Anisotropy'].default_value = 0.30
    k.link(k.attribute('density') * 1.0, volume.inputs['Density'])
    k.link(volume, k.node('ShaderNodeOutputMaterial').inputs['Volume'])
    return m


def drifting_material(ctx):
    m, k = new_material('Particles')
    finish(ctx, k, k.node('ShaderNodeBsdfDiffuse', {'Color': (0.75, 0.82, 0.72, 1)}))
    return m


def weather_rock(ctx, m):
    """Add an algae film and the water haze to an imported rock material."""
    k = Nodes(m.node_tree)
    out = [n for n in m.node_tree.nodes if n.type == 'OUTPUT_MATERIAL'][0]
    surface = out.inputs['Surface'].links[0].from_socket
    shader = surface.node
    base = shader.inputs['Base Color']
    original = base.links[0].from_socket if base.links else (0.3, 0.3, 0.3)
    film = k.mix(k.noise(k.position(), 9.0, 5.0, 0.65), (0.10, 0.085, 0.045), (0.36, 0.29, 0.18))
    k.link(k.mix(0.55, original, film), base)
    shader.inputs['Roughness'].default_value = 0.9
    haze = k.node('ShaderNodeGroup')
    haze.node_tree = ctx.haze
    k.link(surface, haze.inputs[0])
    k.link(haze, out.inputs['Surface'])
