"""Render a shot on one computer. Works on Windows, Linux and macOS, with any GPU Cycles supports.

    python pipeline/render.py eye --frames 48                  one quick photoreal frame
    python pipeline/render.py eye --mode clay                  the whole shot in fast clay
    python pipeline/render.py all --final --resume             the film, in film quality
    python pipeline/render.py crawl --view hero --frames 20    a study camera on another motion

The shot must be baked first (see shots.py). Frames go to renders/<mode>/.

Long renders are split into batches of 12 frames with a fresh Blender for each,
because memory use keeps growing within one Blender run, most of all in clay
renders of eye and colour. If something stops half way, run the same command
again with --resume.

Blender is taken from the BLENDER environment variable, or from PATH.
"""
import argparse
import os
import subprocess
import sys

from frames import chunks, find_program

HERE = os.path.dirname(os.path.abspath(__file__))
FILM = dict(eye=96, colour=120, reach=120, top=96, umbrella=120, jetexit=168)      # frames, in film order
DRAFT = dict(res='960x540', samples=32, dice=3.0)
FINAL = dict(res='1920x1080', samples=128, dice=1.5)
BATCH = 12
WORTH_SHOWING = ('FRAME', 'DEVICE', 'SAVED', 'Error', 'Traceback', 'line ', 'memory', 'NO SILT', 'WARNING on')


def scene_command(cache, geo, shot, mode, out, frames, settings, resume=False, device=None):
    """The Blender command line for one batch."""
    command = [find_program('BLENDER', 'blender'), '-b', '--factory-startup', '--python-exit-code', '1',
               '--python', os.path.join(HERE, 'scene.py'), '--', '--cache', cache, '--geo', geo,
               '--shot', shot, '--mode', mode, '--out', out, '--frames', frames,
               '--res', settings['res'], '--samples', str(settings['samples']), '--dice', str(settings['dice'])]
    if resume:
        command.append('--resume')
    if device:
        command += ['--device', device]
    return command


def run(command, log=print, env=None):
    """Run a command, pass on the lines worth reading, and return the process when it is done."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding='utf-8', errors='replace', env=env)
    for line in process.stdout:
        if any(word in line for word in WORTH_SHOWING):
            log(line.rstrip()[:300])
    process.stdout.close()
    return process


def batches(text, total, size):
    """Split a --frames value into the values for each Blender run.

    Ranges keep their dash, because scene.py turns motion blur on for ranges.
    """
    if ',' in text:
        numbers = text.split(',')
        return [','.join(numbers[i:i + size]) for i in range(0, len(numbers), size)]
    if text and '-' not in text:
        return [text]
    first, last = map(int, text.split('-')) if text else (1, total)
    return [f'{a}-{b}' for a, b in chunks(range(first, last + 1), size)]


def baked_files(work, name):
    """Cache folder and geometry file of a shot, or a clear message if they are missing."""
    cache = os.path.join(work, name)
    geo = os.path.join(work, 'geo.npz')
    if not os.path.exists(geo):
        raise SystemExit(f'{geo} is missing. Run: python pipeline/geo.py {geo}')
    if not os.path.exists(os.path.join(cache, 'anim.npz')):
        raise SystemExit(f'{cache} is not baked yet. Run: python pipeline/shots.py {name} {geo} {work}')
    return cache, geo


def frame_count(cache):
    import numpy as np
    with np.load(os.path.join(cache, 'anim.npz')) as anim:
        return int(anim['n'])


def render(name, args, settings):
    cache, geo = baked_files(args.work, name)
    shot = args.view or f's_{name}'
    out = args.out or os.path.join('renders', args.mode)
    todo = batches(args.frames, frame_count(cache), args.batch)
    for i, frames in enumerate(todo):
        print(f'{name}: batch {i + 1} of {len(todo)}, frames {frames}', flush=True)
        command = scene_command(cache, geo, shot, args.mode, out, frames, settings, args.resume, args.device)
        code = run(command, lambda line: print(' ', line, flush=True)).wait()
        if code:
            raise SystemExit(f'Blender stopped with code {code}. Run the same command with --resume to go on.')
    print(f'{name}: frames are in {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot', help=f"{', '.join(FILM)}, all, or another baked motion together with --view")
    ap.add_argument('--mode', default='look', choices=('look', 'clay'))
    ap.add_argument('--frames', default='', help='48, or 1,24,48, or 1-24; default: the whole shot')
    ap.add_argument('--final', action='store_true', help='film settings: 1920x1080, 128 samples, dice 1.5')
    ap.add_argument('--res', help=f"width x height (draft: {DRAFT['res']})")
    ap.add_argument('--samples', type=int, help=f"(draft: {DRAFT['samples']})")
    ap.add_argument('--dice', type=float, help=f"triangle size in pixels; higher needs less memory (draft: {DRAFT['dice']})")
    ap.add_argument('--batch', type=int, default=BATCH, help='frames per Blender run')
    ap.add_argument('--view', help='study camera: hero, face, siphon, side, three, top, swim, suckers')
    ap.add_argument('--device', help='only use GPUs whose name contains this text, for example "RX 9070"')
    ap.add_argument('--work', default='build', help='folder with geo.npz and the baked shots')
    ap.add_argument('--out', help='folder for the frames (default: renders/<mode>)')
    ap.add_argument('--resume', action='store_true', help='skip frames that are already finished')
    args = ap.parse_args()
    if args.shot not in FILM and args.shot != 'all' and not args.view:
        ap.error(f"unknown shot {args.shot}. Choose from {', '.join(FILM)}, all, or add --view")
    settings = dict(FINAL if args.final else DRAFT)
    for key in settings:
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    for name in FILM if args.shot == 'all' else [args.shot]:
        render(name, args, settings)


if __name__ == '__main__':
    sys.exit(main())
