"""Join the rendered frames into the film with ffmpeg.

    python pipeline/join.py renders/final film.mp4
    python pipeline/join.py renders/look eye.mp4 --shots eye

The shots are cut together in film order: eye, colour, reach, top, umbrella,
jetexit. The colour grade top-grade.cube is applied to "top" only.

ffmpeg is taken from the FFMPEG environment variable, or from PATH.
"""
import argparse
import os
import subprocess
import sys

from frames import find_program, frame_path, is_complete
from render import FILM

FPS = 24
LUT = 'top-grade.cube'
HERE = os.path.dirname(os.path.abspath(__file__))
TO_VIDEO = 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1'


def missing_frames(folder, shots):
    return [frame_path(folder, s, f) for s in shots for f in range(1, FILM[s] + 1)
            if not is_complete(frame_path(folder, s, f))]


def ffmpeg_command(folder, output, shots, crf):
    command = [find_program('FFMPEG', 'ffmpeg'), '-y', '-loglevel', 'error']
    filters = []
    for i, shot in enumerate(shots):
        pattern = os.path.join(os.path.abspath(folder), f's_{shot}_%04d.png')
        command += ['-framerate', str(FPS), '-start_number', '1', '-i', pattern]
        grade = f'format=rgb24,lut3d={LUT},' if shot == 'top' else ''
        filters.append(f'[{i}:v]trim=end_frame={FILM[shot]},{grade}{TO_VIDEO}[v{i}]')
    inputs = ''.join(f'[v{i}]' for i in range(len(shots)))
    filters.append(f'{inputs}concat=n={len(shots)}:v=1:a=0[film]')
    return command + ['-filter_complex', ';'.join(filters), '-map', '[film]', '-r', str(FPS),
                      '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf), '-pix_fmt', 'yuv420p',
                      '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                      '-movflags', '+faststart', os.path.abspath(output)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', help='folder with s_eye_0001.png and so on')
    ap.add_argument('output', help='for example film.mp4')
    ap.add_argument('--shots', default=','.join(FILM), help='comma-separated; default: the whole film')
    ap.add_argument('--crf', type=int, default=14, help='quality: lower is better and larger')
    args = ap.parse_args()
    shots = [s for s in FILM if s in args.shots.split(',')]
    unknown = set(args.shots.split(',')) - set(FILM)
    if unknown:
        ap.error(f"unknown shot {', '.join(sorted(unknown))}")
    missing = missing_frames(args.folder, shots)
    if missing:
        sys.exit(f'{len(missing)} frames are missing or incomplete, the first is {missing[0]}')
    # run next to the LUT: a Windows drive letter inside a filter is hard to quote
    subprocess.run(ffmpeg_command(args.folder, args.output, shots, args.crf), check=True, cwd=HERE)
    frames = sum(FILM[s] for s in shots)
    print(f'{args.output}: {frames} frames, {frames / FPS:g} s')


if __name__ == '__main__':
    main()
