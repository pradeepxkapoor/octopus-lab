"""Compare two output folders (or files) array by array.

    python tests/compare_arrays.py <before> <after>

Use it before and after a refactor, on the same machine with the same thread
settings. It reports every .npz, .npy and .pc2 file. Exit code 1 means a
difference.
"""
import os
import sys

import numpy as np


def load(path):
    """Return {name: array} for one file."""
    if path.endswith('.npz'):
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    if path.endswith('.npy'):
        return {'array': np.load(path)}
    raw = np.fromfile(path, np.uint8)               # .pc2: 32-byte header, then floats
    return {'header': raw[:32], 'points': raw[32:].view('<f4')}


def compare(a, b):
    """Print the differences between two files; True if they are identical."""
    x, y = load(a), load(b)
    if set(x) != set(y):
        print('  different names:', sorted(set(x) ^ set(y)))
        return False
    same = True
    for k in x:
        if x[k].dtype != y[k].dtype or x[k].shape != y[k].shape:
            print(f'  {k}: {x[k].dtype}{x[k].shape} against {y[k].dtype}{y[k].shape}')
            same = False
        elif x[k].tobytes() != y[k].tobytes():
            gap = np.abs(x[k].astype(float) - y[k].astype(float)).max()
            print(f'  {k}: values differ, largest gap {gap:g}')
            same = False
    return same


def data_files(folder):
    found = []
    for base, _, names in os.walk(folder):
        found += [os.path.relpath(os.path.join(base, n), folder)
                  for n in names if n.endswith(('.npz', '.npy', '.pc2'))]
    return sorted(found)


def main(before, after):
    if os.path.isfile(before):
        pairs = [(before, after, os.path.basename(before))]
    else:
        names = sorted(set(data_files(before)) | set(data_files(after)))
        pairs = [(os.path.join(before, n), os.path.join(after, n), n) for n in names]
    bad = 0
    for a, b, name in pairs:
        if not (os.path.exists(a) and os.path.exists(b)):
            print('MISSING', name)
            bad += 1
            continue
        same = compare(a, b)
        bad += not same
        print('same     ' if same else 'DIFFERENT', name)
    print(f'{len(pairs) - bad} of {len(pairs)} files identical')
    return 1 if bad or not pairs else 0


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
