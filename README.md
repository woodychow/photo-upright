# photo-upright

[![PyPI](https://img.shields.io/pypi/v/photo-upright)](https://pypi.org/project/photo-upright/)

Tells which way up a scanned film photo goes.

## Why it exists

A digital camera records which way it was held. Film does not. A picture taken with a film camera on its side comes out of the scanner on its side, and a strip that went in from the wrong end comes out upside down. Nothing in the scan says so, and someone has to turn the frames by hand, roll after roll.

`photo-upright` looks at the picture itself and tells how many quarter turns it needs. When it cannot tell, it says so and leaves that frame to you.

It is made for analog film photography, not as a general-purpose library. Its models learned from photos made to look like film scans, with grain, color shifts, light leaks and leftover frame edges, many of them in black and white. It was written for **Auto Orient** in [NegPy](https://github.com/marcinz606/NegPy), and other film software is welcome to use it.

## Install

```bash
pip install photo-upright
```

It needs only NumPy, Pillow and ONNX Runtime, and runs on the CPU in [a fraction of a second](#speed).

Newer versions of ONNX Runtime send usage data to Microsoft. photo-upright turns that off by setting `ORT_DISABLE_TELEMETRY=1` before it loads ONNX Runtime. If your app loads ONNX Runtime first, set it there.

## Use

```python
import numpy as np
from PIL import Image, ImageOps
from photo_upright import auto_orient, download_model

download_model()  # 10 MB, once

photo = ImageOps.exif_transpose(Image.open("scan.jpg"))
answer = auto_orient(photo)

if answer.unsure:
    print("Cannot tell")
else:
    upright = np.rot90(np.asarray(photo), answer.turns_ccw)
```

For a photo of a bear that needs one quarter turn, the answer holds:

```python
answer.turns_ccw   # 1
answer.unsure      # False
answer.confidence  # 0.83
answer.probs       # (0.05, 0.83, 0.06, 0.06), for 0, 1, 2 and 3 turns
```

* `auto_orient(picture)` takes a Pillow image, or a NumPy `uint8` RGB array of shape `(H, W, 3)`. The picture has to be a positive, so invert a negative first. It does not read the EXIF orientation: the answer is for the pixels as they are.
* `turns_ccw` is 0 to 3 quarter turns counter-clockwise, as `np.rot90` counts them. It is 0 when `unsure` is true.
* `probs` scores each of the four answers, and the scores add up to 1. `confidence` is the highest score. A clear photo gets about 0.8, not 1, and below 0.6 the answer is always `unsure`.
* When it is `unsure`, `np.argmax(answer.probs)` is still its best guess. That was right for 27 of 49 such test photos.
* `download_model(path=file)` puts the model somewhere else. Then call `auto_orient(picture, path=file)`.

### Two models

There is a `"lite"` model, which is the default, and a `"full"` one. The full model is right a little more often and needs a larger download:

```python
download_model("full")  # 43 MB, once
answer = auto_orient(photo, model="full")
```

An app can offer both. `MODELS["full"].bytes` is the size of the download, and `.url` and `.sha256` are there for an app that downloads the file itself.

### On the GPU

The model runs on the CPU unless you ask for the GPU:

```python
answer = auto_orient(photo, model="full", device="gpu")
```

| GPU | ONNX Runtime package | Tested |
|---|---|---|
| Mac | `onnxruntime` 1.21 or newer | Yes, with the same answers as on the CPU |
| NVIDIA, on Windows or Linux | `onnxruntime-gpu`, with [CUDA and cuDNN](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) | No |
| Any DirectX 12 card, on Windows (not on ARM) | `onnxruntime-directml` | No |

Where the GPU cannot be used, `auto_orient` raises a `RuntimeError`. Use the CPU then.

The last two should work. If you try one, please [say how it went](https://github.com/woodychow/photo-upright/issues). Their packages take the place of `onnxruntime`. For an NVIDIA card, for example:

```bash
pip uninstall -y onnxruntime onnxruntime-gpu
pip install onnxruntime-gpu
```

* Do this after installing photo-upright, and again after each update of it, because pip then brings `onnxruntime` back.
* If CUDA itself comes from pip or PyTorch, call `onnxruntime.preload_dlls()` before the first photo.

A Mac converts the model first and keeps the result:

| On a Mac | Lite | Full |
|---|---|---|
| First photo ever | 1 to 4 s | 1 to 4 s |
| First photo after each start of your app | under 1 s | under 1 s |
| Converted model, in `~/.cache/photo-upright/coreml` | 41 MB | 172 MB |
| Copy that macOS makes of it | 20 MB | 86 MB |

* The conversion needs 500 MB free on the disk.
* A model that has not been used for 30 days is removed at the next start on the GPU. If you delete the folder yourself, macOS keeps its old copy and adds another one next time.
* With older versions of ONNX Runtime, such as 1.23.2, your app's other Python threads wait during the conversion.

### A roll of film

Strips of film often go into a scanner upside down. `smooth_roll` uses the neighbors of each frame to settle the ones that are nearly sure:

```python
from photo_upright import smooth_roll

answers = smooth_roll([auto_orient(frame) for frame in frames_in_scan_order])
```

## How good it is

Right / not sure / wrong:

| Photos | Lite | Full |
|---|---|---|
| **Film** | | |
| Color negative and slide scans, inverted and cropped by NegPy (113) | 106 / 7 / 0 | 109 / 4 / 0 |
| Other film photos: black-and-white, color negative and slides (414) | 400 / 14 / 0 | 404 / 10 / 0 |
| **Photos from the web** | | |
| Random ones (3,879) | 83.2% / 15.9% / 0.9% | 85.2% / 14.0% / 0.8% |
| With text (541) | 93.2% / 6.1% / 0.7% | 93.0% / 6.1% / 0.9% |
| People lying down (578) | 96.4% / 3.5% / 0.2% | 96.5% / 3.3% / 0.2% |
| Cats and dogs lying down (236) | 91.9% / 6.8% / 1.3% | 94.5% / 4.7% / 0.8% |

The models never saw these photos in training. Every web photo that came out wrong was checked by eye: wrong labels were corrected, and photos without a clear way up left out. The web photos are the harder test: the random ones include drawings, charts and textures that few people would put on film. Sleeping pets, coins and close-ups are the most likely to be turned wrong.

## Speed

One photo on an Apple M4 Pro with 12 cores and ONNX Runtime 1.32.0, without opening the file:

| Photo | Lite, CPU | Lite, GPU | Full, CPU | Full, GPU |
|---|---|---|---|---|
| 1024 × 683 | 0.07 s | 0.02 s | 0.08 s | 0.03 s |
| 12 megapixels | 0.12 s | 0.08 s | 0.13 s | 0.10 s |
| 24 megapixels | 0.18 s | 0.15 s | 0.18 s | 0.17 s |
| 60 megapixels | 0.35 s | 0.35 s | 0.34 s | 0.37 s |
| 1024 × 683, four at a time | 35 a second | 140 a second | 28 a second | 35 to 50 a second |

* The GPU saves about 0.05 s a photo, whatever its size. The rest is mostly shrinking large photos, which stays on the CPU.
* Each photo uses two CPU threads.
* The GPU times were taken while the Mac was busy, so they are on the high side. Other GPUs have not been timed.

An older ONNX Runtime can be slower:

| 1024 × 683 | Lite, CPU | Lite, GPU | Full, CPU | Full, GPU |
|---|---|---|---|---|
| 1.32.0 | 0.07 s | 0.02 s | 0.08 s | 0.03 s |
| 1.23.2 | 0.07 s | 0.07 s | 0.31 s | 0.03 s |

On the CPU, the full model is this fast only because 1.32.0 uses the matrix unit (SME) of the M4. On a processor without one, expect about four times the time of the lite model.

These are medians from [`benchmark.py`](https://github.com/woodychow/photo-upright/blob/main/python/benchmark.py). To time your own computer, run this in a copy of the repository:

```bash
uv run --no-project --python 3.13 --with . python python/benchmark.py
```

Add `gpu` at the end for the GPU of a Mac. For other GPUs, run `python python/benchmark.py gpu` where you installed photo-upright.

## Licence

The code and the models are under the [Apache License 2.0](https://github.com/woodychow/photo-upright/blob/main/LICENSE).

The models were trained on photos from Open Images, Wikimedia Commons, CORD and Poly Haven. Their licences (CC BY, CC0, public domain) all allow commercial use. The releases of the [lite](https://github.com/woodychow/photo-upright/releases/tag/model-v0.1.0-alpha) and the [full](https://github.com/woodychow/photo-upright/releases/tag/model-full-v0.1.1-alpha) model list the author, page and licence of each photo. The lite model starts from EfficientViT-B1 and the full one from DINOv2-small (both Apache 2.0). DINOv2, for the lite model, and deep-image-orientation-detection (MIT) were used in training only.

[`training`](https://github.com/woodychow/photo-upright/tree/main/training) has the training code and describes the models.
