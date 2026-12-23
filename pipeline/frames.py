"""Small helpers for finding programs and checking rendered frames. Standard library only."""
import os
import shutil

PNG_END = b'IEND\xaeB`\x82'


def is_complete(path):
    """True if the PNG exists and was written to the end."""
    try:
        with open(path, 'rb') as f:
            f.seek(-len(PNG_END), os.SEEK_END)
            return f.read() == PNG_END
    except OSError:
        return False


def frame_path(folder, shot, frame):
    """Where scene.py writes a frame of a film shot."""
    return os.path.join(folder, f's_{shot}_{frame:04d}.png')


def chunks(frames, size):
    """Split a sorted frame list into (first, last) runs of at most ``size`` frames."""
    runs = []
    for f in frames:
        if runs and f == runs[-1][1] + 1 and f - runs[-1][0] < size:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    return [tuple(r) for r in runs]


def find_program(variable, name):
    """Path of a program: the environment variable first, then PATH."""
    path = os.environ.get(variable) or shutil.which(name)
    if not path:
        raise SystemExit(f'{name} not found. Add it to PATH, or set {variable} to its full path.')
    return path
