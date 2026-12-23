"""Prepare all shots, and render the film on a machine with one or more NVIDIA GPUs.

    python pipeline/farm.py prep                      simulate and bake all six shots, and the silt
    python pipeline/farm.py final [--out renders/final]    every frame, one worker per GPU, resumable

"prep" works on any computer. "final" asks nvidia-smi for the GPUs; without
NVIDIA cards use render.py, which does the same work on one GPU.
"""
import argparse
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from frames import find_program, frame_path, is_complete
from render import BATCH, FILM, FINAL, baked_files, run, scene_command

HERE = os.path.dirname(os.path.abspath(__file__))
TRIES = 4                       # per batch
LONGEST_FIRST = ('jetexit', 'reach', 'colour', 'top', 'umbrella', 'eye')


# ------------------------------------------------------------------ prep
def script(name, *arguments):
    return [sys.executable, os.path.join(HERE, name), *arguments]


def prepare_shot(shot, work):
    """Simulate and bake one shot. Returns the output worth reading, or raises."""
    commands = [script('shots.py', shot, os.path.join(work, 'geo.npz'), work)]
    if shot == 'jetexit':
        cache = os.path.join(work, shot)
        commands.append(script('silt.py', 'sim', cache))
        commands.append([find_program('BLENDER', 'blender'), '-b', '--factory-startup', '--python-exit-code', '1',
                         '--python', os.path.join(HERE, 'silt.py'), '--', 'vdb', cache])
    lines = []
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace',
                                env=dict(os.environ, OPENBLAS_NUM_THREADS='2'))
        if result.returncode:
            raise RuntimeError(f'{shot} failed:\n{(result.stdout + result.stderr)[-1500:]}')
        lines += [line for line in result.stdout.splitlines()
                  if any(word in line for word in ('finite', 'baked', 'VDB', 'silt'))]
    return lines


def prep(args):
    find_program('BLENDER', 'blender')          # say so now, not after ten minutes
    geo = os.path.join(args.work, 'geo.npz')
    if not os.path.exists(geo):
        subprocess.run(script('geo.py', geo), check=True)
    workers = max(2, (os.cpu_count() or 4) // 3)
    failed = False
    with ThreadPoolExecutor(workers) as pool:
        jobs = {shot: pool.submit(prepare_shot, shot, args.work) for shot in LONGEST_FIRST if shot in args.shots}
        for shot, job in jobs.items():
            try:
                print(shot, 'ready\n ', '\n  '.join(job.result()), flush=True)
            except RuntimeError as error:
                failed = True
                print(error, flush=True)
    return 1 if failed else 0


# ------------------------------------------------------------------ final
def count_gpus():
    program = shutil.which('nvidia-smi')
    if not program:
        raise SystemExit('nvidia-smi not found, so there is no NVIDIA GPU to use here.\n'
                         'Use one GPU of any make with: python pipeline/render.py all --final --resume')
    listing = subprocess.run([program, '-L'], capture_output=True, text=True).stdout
    return len([line for line in listing.splitlines() if line.startswith('GPU')])


class Farm:
    """A queue of batches, worked through by one thread per GPU."""

    def __init__(self, args):
        self.args = args
        self.settings = {k: getattr(args, k) for k in FINAL}
        self.frames = {shot: FILM[shot] for shot in FILM if shot in args.shots}
        self.total = sum(self.frames.values())
        self.queue = queue.Queue()
        self.lock = threading.Lock()
        self.start = time.time()
        self.before = self.done = self.total - len(self.missing())
        self.fill_queue()

    def have(self, shot, frame):
        return is_complete(frame_path(self.args.out, shot, frame))

    def missing(self):
        return [(shot, f) for shot, n in self.frames.items() for f in range(1, n + 1) if not self.have(shot, f)]

    def fill_queue(self):
        """The first batch of every shot, then the second, so problems show early."""
        for first in range(1, max(self.frames.values()) + 1, self.args.batch):
            for shot, n in self.frames.items():
                last = min(first + self.args.batch - 1, n)
                if first <= n and not all(self.have(shot, f) for f in range(first, last + 1)):
                    self.queue.put((shot, first, last, 1))

    def frame_done(self, shot, line):
        with self.lock:
            self.done += 1
            each = (time.time() - self.start) / max(1, self.done - self.before)
            left = int(each * (self.total - self.done) / 60)
            print(f'PROGRESS {self.done}/{self.total} {shot} {line} about {left} min left', flush=True)

    def work(self, gpu):
        while True:
            try:
                shot, first, last, attempt = self.queue.get(timeout=3)
            except queue.Empty:
                return

            def log(line):
                if line.startswith('FRAME'):
                    self.frame_done(shot, line)
                else:
                    print(f'gpu{gpu} {shot}', line, flush=True)

            cache, geo = baked_files(self.args.work, shot)
            command = scene_command(cache, geo, f's_{shot}', 'look', self.args.out, f'{first}-{last}',
                                    self.settings, resume=True)
            code = run(command, log, dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))).wait()
            lost = [f for f in range(first, last + 1) if not self.have(shot, f)]
            if lost:
                print(f'{shot} {first}-{last}: exit code {code}, missing {lost}, try {attempt} of {TRIES}', flush=True)
                if attempt < TRIES:
                    self.queue.put((shot, lost[0], lost[-1], attempt + 1))

    def run(self, gpus):
        print('GPUs', gpus, 'frames already done', self.before, flush=True)
        threads = [threading.Thread(target=self.work, args=(gpu,)) for gpu in range(gpus)]
        for t in threads:
            t.start()
            time.sleep(4)                   # stagger the memory peaks of scene building
        for t in threads:
            t.join()
        missing = self.missing()
        print(f'FINISHED in {(time.time() - self.start) / 60:.1f} min, missing {len(missing)}', missing[:10])
        return 1 if missing else 0


def final(args):
    gpus = count_gpus()
    for shot in args.shots:
        baked_files(args.work, shot)
    os.makedirs(args.out, exist_ok=True)
    return Farm(args).run(gpus)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('task', choices=('prep', 'final'))
    ap.add_argument('--shots', default=','.join(FILM), help='comma-separated; default: all six')
    ap.add_argument('--work', default='build')
    ap.add_argument('--out', default=os.path.join('renders', 'final'))
    ap.add_argument('--res', default=FINAL['res'])
    ap.add_argument('--samples', type=int, default=FINAL['samples'])
    ap.add_argument('--dice', type=float, default=FINAL['dice'])
    ap.add_argument('--batch', type=int, default=BATCH, help='frames per Blender run')
    args = ap.parse_args()
    args.shots = args.shots.split(',')
    unknown = [s for s in args.shots if s not in FILM]
    if unknown:
        ap.error(f"unknown shot {', '.join(unknown)}")
    return prep(args) if args.task == 'prep' else final(args)


if __name__ == '__main__':
    sys.exit(main())
