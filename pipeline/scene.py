"""Build one shot in Blender from the baked caches, then render it or save it.

    blender -b --factory-startup --python pipeline/scene.py -- \
        --cache build/eye --geo build/geo.npz --shot s_eye --mode look --frames 48 --out renders

render.py calls this for you with sensible settings; use it directly for full control.

--mode    look (photoreal, Cycles) or clay (fast grey-box look, Workbench)
--shot    a film camera (s_eye, s_colour, s_reach, s_top, s_umbrella, s_jetexit)
          or a study camera (hero, face, siphon, side, three, top, swim, suckers)
--frames  7 | 1,5,9 | 1-12 | empty for all. Motion blur is on for ranges only.
--dice    size of the finest triangles in pixels; higher needs less memory
--save    write a .blend instead of, or as well as, rendering
"""
import argparse
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenekit import materials, output  # noqa: E402
from scenekit.camera import NAMES, add_camera  # noqa: E402
from scenekit.context import Context  # noqa: E402
from scenekit.octopus import add_octopus  # noqa: E402
from scenekit.seabed import add_seabed, clear_view  # noqa: E402
from scenekit.water import add_water  # noqa: E402

REPOSITORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_arguments():
    ap = argparse.ArgumentParser(prog='scene.py', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=REPOSITORY, help='folder that contains assets/')
    ap.add_argument('--cache', required=True, help='folder with skin.pc2 and anim.npz')
    ap.add_argument('--geo', required=True, help='geo.npz the caches were baked from')
    ap.add_argument('--mode', default='look', choices=('look', 'clay'))
    ap.add_argument('--shot', default='hero', choices=NAMES)
    ap.add_argument('--save', help='.blend file to write')
    ap.add_argument('--out', help='folder for the frames')
    ap.add_argument('--frames', default='')
    ap.add_argument('--step', type=int, default=1, help='every n-th frame of a range')
    ap.add_argument('--res', default='1280x720')
    ap.add_argument('--samples', type=int, default=96)
    ap.add_argument('--dice', type=float, default=1.3)
    ap.add_argument('--ev', type=float, default=0.0, help='exposure')
    ap.add_argument('--device', help='only use GPUs whose name contains this text')
    ap.add_argument('--resume', action='store_true', help='skip frames that are already finished')
    ap.add_argument('--fingerprint', help=argparse.SUPPRESS)        # used by tests/scene_fingerprint.py
    return ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])


def build(args):
    """Build the whole scene and return its context."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = Context(args)
    if ctx.look:
        ctx.haze = materials.haze_group(ctx)
    add_octopus(ctx)
    particles = add_seabed(ctx)
    if ctx.look:
        add_water(ctx)
    camera_path, target_path = add_camera(ctx)
    if ctx.look:
        particles.clear_lens(camera_path)
        clear_view(ctx, camera_path, target_path)
    output.set_up_render(ctx, args)
    return ctx


def main():
    args = parse_arguments()
    ctx = build(args)
    if args.save:
        output.save_blend(args.save)
    if args.out:
        output.render_frames(ctx, args)


main()
