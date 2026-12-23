"""Make top-grade.cube, the colour grade for the "top" shot.

    python pipeline/top_grade.py [out.cube]

Seen from straight above, the water haze flattens the picture. The grade puts
contrast back around the sand's mid tone, warms the sand, and leaves the red
animal its own colour. join.py applies the result to that shot only.
"""
import os
import sys

import numpy as np

SIZE = 33                       # grid points per colour channel


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def contrast(x):
    """Contrast curve around the sand's mid tone."""
    return np.interp(x, [0, 0.18, 0.34, 0.50, 0.62, 0.76, 0.88, 1],
                     [0, 0.10, 0.225, 0.415, 0.575, 0.79, 0.915, 1])


def sand_ramp(luma):
    """Colour of the sand from shadow to highlight."""
    stops = [0, 0.2, 0.42, 0.62, 0.8, 1]
    channels = ([0.0, 0.045, 0.28, 0.55, 0.85, 1.0],
                [0.0, 0.235, 0.46, 0.65, 0.83, 1.0],
                [0.0, 0.25, 0.455, 0.61, 0.75, 0.97])
    return np.stack([np.interp(luma, stops, c) for c in channels], -1)


def grade(c):
    """Grade an (n, 3) array of display colours, 0..1."""
    luma = c @ [0.2126, 0.7152, 0.0722]
    red = smoothstep(0.05, 0.24, c[:, 0] - np.maximum(c[:, 1], c[:, 2]))[:, None]
    curved = contrast(luma)
    gain = (curved / np.maximum(luma, 1e-3))[:, None]
    sand = 0.42 * np.clip(c * gain, 0, 1) + 0.58 * sand_ramp(curved)
    animal_luma = contrast(luma * 0.95 + 0.065)
    animal = np.clip(animal_luma[:, None] + (c - luma[:, None]) * 1.22, 0, 1)
    return np.clip(sand * (1 - red) + animal * red, 0, 1)


def main(path):
    g = np.linspace(0, 1, SIZE)
    B, G, R = np.meshgrid(g, g, g, indexing='ij')               # .cube files count red fastest
    colours = np.stack([R, G, B], -1).reshape(-1, 3)
    with open(path, 'w', newline='\n') as f:
        f.write(f'LUT_3D_SIZE {SIZE}\n')
        f.write('\n'.join('%.5f %.5f %.5f' % tuple(x) for x in grade(colours)))
    print('saved', path)


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, 'top-grade.cube'))
