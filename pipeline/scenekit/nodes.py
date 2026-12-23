"""A small language for building node trees.

    k = Nodes(material.node_tree)
    spots = k.smooth(0.2, 0.1, k.voronoi(position, 60.0).outputs['Distance'])
    colour = k.mix(spots * 0.5, RED, WHITE)

``Field`` wraps a node socket so that + - * / build Math nodes.
"""
import bpy


class Field:
    """The output of a node, with arithmetic."""

    def __init__(self, nodes, socket):
        self.nodes = nodes
        self.socket = socket

    def __add__(self, other): return self.nodes.math('ADD', self, other)
    def __radd__(self, other): return self.nodes.math('ADD', other, self)
    def __sub__(self, other): return self.nodes.math('SUBTRACT', self, other)
    def __rsub__(self, other): return self.nodes.math('SUBTRACT', other, self)
    def __mul__(self, other): return self.nodes.math('MULTIPLY', self, other)
    def __rmul__(self, other): return self.nodes.math('MULTIPLY', other, self)
    def __truediv__(self, other): return self.nodes.math('DIVIDE', self, other)
    def __mod__(self, other): return self.nodes.math('MODULO', self, other)
    def __pow__(self, other): return self.nodes.math('POWER', self, other)
    def __abs__(self): return self.nodes.math('ABSOLUTE', self)
    def maximum(self, other): return self.nodes.math('MAXIMUM', self, other)
    def minimum(self, other): return self.nodes.math('MINIMUM', self, other)
    def sqrt(self): return self.nodes.math('SQRT', self)
    def sin(self): return self.nodes.math('SINE', self)
    def exp(self): return self.nodes.math('EXPONENT', self)
    def floor(self): return self.nodes.math('FLOOR', self)


class Nodes:
    """Adds nodes to one node tree. All methods that return values return a Field."""

    def __init__(self, tree):
        self.tree = tree
        self.x = 0

    # -------------------------------------------------- basics
    def node(self, kind, inputs=None, **settings):
        """New node. ``inputs`` maps a socket name or index to a value or a Field."""
        node = self.tree.nodes.new(kind)
        self.x += 30
        node.location = (self.x, -self.x % 700)
        for name, value in settings.items():
            setattr(node, name, value)
        for key, value in (inputs or {}).items():
            self.set(node, key, value)
        return node

    @staticmethod
    def socket(node, key):
        if isinstance(key, int):
            return node.inputs[key]
        for s in node.inputs:
            if s.name == key and s.enabled:
                return s
        raise KeyError(f'{node.bl_idname}: {key} not in {[s.name for s in node.inputs]}')

    def link(self, source, target):
        """Connect a Field, socket or node to an input socket."""
        if isinstance(source, Field):
            source = source.socket
        elif isinstance(source, bpy.types.Node):
            source = source.outputs[0]
        self.tree.links.new(source, target)

    def set(self, node, key, value):
        """Set an input to a constant, or connect it."""
        self.put(self.socket(node, key), value)

    def put(self, socket, value):
        if isinstance(value, (Field, bpy.types.NodeSocket, bpy.types.Node)):
            self.link(value, socket)
        else:
            socket.default_value = value

    def out(self, node, key=0):
        """One output of a node as a Field."""
        return Field(self, node.outputs[key])

    def active_out(self, node, name=None):
        """The output in use, for nodes whose sockets depend on their data type."""
        return Field(self, [s for s in node.outputs if s.enabled and name in (None, s.name)][0])

    # -------------------------------------------------- values
    def math(self, operation, a, b=0.0, c=0.0):
        node = self.node('ShaderNodeMath', operation=operation, use_clamp=False)
        for i, value in enumerate((a, b, c)):
            self.set(node, i, value)
        return self.out(node)

    def smooth(self, a, b, x, lo=0.0, hi=1.0):
        """Smoothstep of x from a to b, mapped to lo..hi."""
        return self.out(self.node('ShaderNodeMapRange', {
            'Value': x, 'From Min': a, 'From Max': b, 'To Min': lo, 'To Max': hi}, interpolation_type='SMOOTHSTEP'))

    def lerp(self, f, a, b):
        """a where f = 0, b where f = 1."""
        return self.math('ADD', self.math('MULTIPLY', a, self.math('SUBTRACT', 1.0, f)), self.math('MULTIPLY', b, f))

    def mix(self, f, a, b, blend='MIX'):
        """Mix two colours."""
        node = self.node('ShaderNodeMix', data_type='RGBA', blend_type=blend, clamp_factor=True)
        for socket, value in zip([s for s in node.inputs if s.enabled], (f, a, b)):
            self.put(socket, (*value, 1.0)[:4] if isinstance(value, tuple) else value)
        return self.active_out(node)

    def attribute(self, name, output='Fac', kind='GEOMETRY'):
        return self.out(self.node('ShaderNodeAttribute', attribute_name=name, attribute_type=kind), output)

    def value(self, start=None):
        node = self.node('ShaderNodeValue')
        if start is not None:
            node.outputs[0].default_value = start
        return self.out(node)

    def keyed_value(self, values):
        """A value with one keyframe per frame."""
        field = self.value()
        for frame, value in enumerate(values):
            field.socket.default_value = float(value)
            field.socket.keyframe_insert('default_value', frame=frame + 1)
        return field

    def clock(self, fps, speed):
        """Time in seconds times speed, from a driver."""
        field = self.value()
        field.socket.driver_add('default_value').driver.expression = f'frame/{fps}*{speed}'
        return field

    # -------------------------------------------------- vectors
    def vector(self, operation, a, b=None, output=0):
        node = self.node('ShaderNodeVectorMath', {0: a}, operation=operation)
        if b is not None:
            self.set(node, 1, b)
        return self.out(node, output)

    def scale(self, v, factor):
        return self.out(self.node('ShaderNodeVectorMath', {0: v, 'Scale': factor}, operation='SCALE'))

    def move(self, v, offset):
        return self.vector('ADD', v, offset)

    def xyz(self, v):
        node = self.node('ShaderNodeSeparateXYZ', {0: v})
        return [self.out(node, i) for i in range(3)]

    def rgb(self, colour):
        node = self.node('ShaderNodeSeparateColor', {0: colour})
        return [self.out(node, i) for i in range(3)]

    def position(self):
        return self.out(self.node('ShaderNodeNewGeometry'), 'Position')

    # -------------------------------------------------- patterns
    def noise(self, vector, scale, detail=3.0, roughness=0.55, w=None, colour=False):
        node = self.node('ShaderNodeTexNoise', {
            'Vector': vector, 'Scale': scale, 'Detail': detail, 'Roughness': roughness},
            noise_dimensions='4D' if w is not None else '3D')
        if w is not None:
            self.set(node, 'W', w)
        return self.out(node, 1 if colour else 0)

    def noise_offset(self, vector, scale, detail, w=None):
        """Noise as a vector around zero, to push patterns out of shape."""
        return self.vector('SUBTRACT', self.noise(vector, scale, detail, w=w, colour=True), (0.5, 0.5, 0.5))

    def voronoi(self, vector, scale, feature='F1'):
        return self.node('ShaderNodeTexVoronoi', {'Vector': vector, 'Scale': scale, 'Randomness': 1.0},
                         voronoi_dimensions='3D', feature=feature)

    def cells(self, vector, scale):
        """Distance to the cell centre, and three random numbers per cell."""
        node = self.voronoi(vector, scale)
        return self.out(node, 'Distance'), self.rgb(self.out(node, 'Color'))

    # -------------------------------------------------- shaders
    def principled(self, **inputs):
        """Principled BSDF. Underscores in the names stand for spaces."""
        return self.node('ShaderNodeBsdfPrincipled', {k.replace('_', ' '): v for k, v in inputs.items()})

    def bump(self, strength, distance, height):
        return self.out(self.node('ShaderNodeBump', {'Strength': strength, 'Distance': distance, 'Height': height}))

    def displacement(self, height):
        return self.out(self.node('ShaderNodeDisplacement', {'Height': height, 'Midlevel': 0.0, 'Scale': 1.0}))

    def mix_shaders(self, f, a, b):
        node = self.node('ShaderNodeMixShader', {0: f})
        self.link(a, node.inputs[1])
        self.link(b, node.inputs[2])
        return self.out(node)
