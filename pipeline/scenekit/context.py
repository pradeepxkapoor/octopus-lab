"""Everything the scene parts need to know about the shot being built."""
import os

import bpy
import numpy as np

import sim

# in-scattered light looking down and looking up through the water
HAZE_LOW = (0.020, 0.115, 0.125)
HAZE_LOW_TOP = (0.026, 0.205, 0.232)
HAZE_HIGH = (0.075, 0.33, 0.33)


class Context:
    """Baked data, options and scene handles for one shot."""

    def __init__(self, args):
        self.root = os.path.abspath(args.root)
        self.cache = os.path.abspath(args.cache)
        self.shot = args.shot                               # s_eye ... s_jetexit, or a study camera
        self.look = args.mode == 'look'                     # photoreal; otherwise clay
        self.film = self.shot.startswith('s_')
        self.changes_skin = self.shot in ('s_eye', 's_colour')      # pale skin that can turn red
        self.dice = args.dice

        self.anim = np.load(os.path.join(self.cache, 'anim.npz'))
        self.geo = dict(np.load(args.geo))
        self.fps = int(self.anim['fps'])
        self.frames = int(self.anim['n'])
        self.has_rock = 'rocks' in self.anim.files
        sim.set_rocks(self.anim['rocks'] if self.has_rock else None)
        self.check_same_body()

        top = self.shot == 's_top'
        self.haze_density = 0.44 if top else 0.40
        self.haze_low = HAZE_LOW_TOP if top else HAZE_LOW
        self.haze_high = HAZE_HIGH
        self.haze = None                                    # node group, set by materials.py

        self.scene = bpy.context.scene
        self.collection = self.scene.collection
        self.scene.render.fps = self.fps
        self.scene.frame_start = 1
        self.scene.frame_end = self.frames

    def check_same_body(self):
        """Caches only fit the body they were baked from."""
        baked, built = len(self.anim['first']), len(self.geo['V'])
        if baked != built:
            raise SystemExit(f'{self.cache} was baked from a body with {baked} vertices, but the geometry '
                             f'file has {built}. Run geo.py and shots.py again.')

    @property
    def centre(self):
        """Middle of the set, metres."""
        if self.shot == 's_jetexit':
            return np.array([-0.24, 0.0, 0.05])
        if self.shot == 's_reach':
            return np.array([0.10, 0.0, 0.05])
        path = self.anim['p']
        return path[len(path) // 2].astype(float)

    @property
    def scatter_centre(self):
        """Middle of the rocks and the water surface."""
        return self.centre if self.film else self.anim['p'].mean(0)

    def cache_file(self, *names):
        return os.path.join(self.cache, *names)

    def add(self, name, data):
        """New object in the scene."""
        o = bpy.data.objects.new(name, data)
        self.collection.objects.link(o)
        return o

    def asset_folder(self, name):
        """The folder in assets/ whose name contains ``name``."""
        assets = os.path.join(self.root, 'assets')
        for d in sorted(os.listdir(assets)):
            if name in d:
                return os.path.join(assets, d)
        raise FileNotFoundError(f'no asset folder called {name} in {assets}')
