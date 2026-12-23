"""Clay contact sheet: several frames of a shot side by side, to check movement quickly.

    python pipeline/sheet.py reach 1,25,49,73,97,120 reach-sheet.png
    python pipeline/sheet.py crawl 1,90,180 crawl-sheet.png --view side

Blender comes from BLENDER or PATH, ffmpeg from FFMPEG or PATH.
"""
import argparse
import os
import subprocess
import tempfile

from frames import find_program
from render import BATCH, DRAFT, FILM, baked_files, batches, frame_count, run, scene_command

COLUMNS = 3
WIDTH = 1920


def stack(images, output):
    """Put the images in rows of three."""
    command = [find_program('FFMPEG', 'ffmpeg'), '-y', '-loglevel', 'error']
    for image in images:
        command += ['-i', image]
    if len(images) > 1:
        cells = []
        for i in range(len(images)):
            column, row = i % COLUMNS, i // COLUMNS
            x = ('0', 'w0', 'w0+w0')[column]
            y = '+'.join(['h0'] * row) or '0'
            cells.append(f'{x}_{y}')
        graph = f'xstack=inputs={len(images)}:layout={"|".join(cells)}:fill=black,scale={WIDTH}:-1'
    else:
        graph = f'scale={WIDTH}:-1'
    subprocess.run(command + ['-filter_complex', graph, '-frames:v', '1', '-update', '1', output], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot', help=f"{', '.join(FILM)}, or another baked motion together with --view")
    ap.add_argument('frames', help='1,25,49 or 1-12')
    ap.add_argument('output', help='image file to write')
    ap.add_argument('--view', help='study camera, see scene.py')
    ap.add_argument('--mode', default='clay', choices=('clay', 'look'))
    ap.add_argument('--res', default='960x540', help='size of each frame')
    ap.add_argument('--work', default='build')
    args = ap.parse_args()
    if args.shot not in FILM and not args.view:
        ap.error(f"unknown shot {args.shot}. Choose from {', '.join(FILM)}, or add --view")
    cache, geo = baked_files(args.work, args.shot)
    with tempfile.TemporaryDirectory() as folder:
        for frames in batches(args.frames, frame_count(cache), BATCH):
            command = scene_command(cache, geo, args.view or f's_{args.shot}', args.mode, folder, frames,
                                    dict(DRAFT, res=args.res))
            if run(command).wait():
                raise SystemExit('Blender failed, see above')
        images = sorted(os.path.join(folder, name) for name in os.listdir(folder))
        stack(images, args.output)
    print(f'{args.output}: {len(images)} frames')


if __name__ == '__main__':
    main()
