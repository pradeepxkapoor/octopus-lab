# Octopus Lab

A procedural octopus made with Python and Blender: the body is generated, the arms are simulated, and the skin is painted by code.

![Clay renders on the left, final renders on the right](docs/images/clay-next-to-final.jpg)

*Clay on the left, final on the right.*

It has 1,185 suckers and 84 simulated points in each arm. It stars in a 30-second film of six shots: 720 frames at 24 fps.

| | | |
|---|---|---|
| ![Eye](docs/images/eye.jpg) | ![Colour change](docs/images/colour-change.jpg) | ![Umbrella](docs/images/umbrella.jpg) |

## How it works

1. **Body** (`geo.py`): describes the octopus as one smooth shape and turns it into a mesh with suckers.
2. **Movement** (`sim.py`, `shots.py`): each arm is a chain of points that bends, stretches, grips and pushes against water and sand.
3. **Wrapping** (`bake.py`): wraps skin and suckers around the moving arms and saves every frame.
4. **Silt** (`silt.py`): makes the cloud of sand for the last shot.
5. **Picture** (`scene.py`, `scenekit/`): builds the skin, sea, light and camera in Blender and renders.

The movement is inspired by published octopus research, linked in [CREDITS.md](CREDITS.md). It is animation, not a scientific model.

## You need

- Python 3.12 or newer
- Blender. Developed and tested with 5.3.1; the film was rendered with 5.2.4 LTS
- ffmpeg, only to join frames into a video

If Blender is not on your PATH, set `BLENDER` to the program. In PowerShell:

```powershell
$env:BLENDER = "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
```

`FFMPEG` works the same way.

## Quick start

```
git clone https://github.com/pradeepxkapoor/octopus-lab.git
cd octopus-lab
pip install -r requirements.txt

python pipeline/geo.py build/geo.npz
python pipeline/shots.py eye build/geo.npz build

python pipeline/render.py eye --mode clay --frames 48
python pipeline/render.py eye --frames 48 --res 480x270 --samples 16
```

The pictures are in `renders/clay` and `renders/look`.

## Render the shots

The shots, in film order: `eye`, `colour`, `reach`, `top`, `umbrella`, `jetexit`.

```
python pipeline/farm.py prep                        # simulate and bake all six, with silt
python pipeline/render.py reach --mode clay         # one shot in fast clay
python pipeline/render.py all --final --resume --out renders/final
python pipeline/join.py renders/final film.mp4
```

`--final` means 1920x1080, 128 samples and dice 1.5. Frames render in batches of 12, because Blender keeps using more memory in long runs. `--resume` skips finished frames. `join.py` applies the colour grade to `top` only.

On a machine with several NVIDIA GPUs, `python pipeline/farm.py final` uses one worker per GPU.

## Change the octopus

- Body shape and suckers: `pipeline/geo.py`
- What it does in each shot: `pipeline/shots.py`
- Skin colours and texture: `pipeline/scenekit/materials.py`
- Cameras: `pipeline/scenekit/camera.py`

After changing the body, run `geo.py` and then `shots.py` again.

## Hardware notes

- Tested on Windows 11 with a Ryzen 7 9700X, 31 GB of memory and a Radeon RX 9070 XT.
- There, building the body took about 17 seconds.
- If your computer also has built-in graphics, pick the fast card by name, for example `--device "RX 9070"`. For one 480x270 test frame this took 6 seconds instead of 16.
- If memory runs out, raise `--dice`.

## Licence

The code is under the [MIT licence](LICENSE). MIT covers the code only: the images in `docs/images` have no licence yet, so please ask before using them. The textures and rocks in `assets` are CC0. See [CREDITS.md](CREDITS.md).
