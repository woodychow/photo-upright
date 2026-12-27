# photo-upright

Tells which way up a scanned film photo goes.

## Why it exists

A digital camera records which way it was held. Film does not. A picture taken with a film camera on its side comes out of the scanner on its side, and a strip that went in from the wrong end comes out upside down. Nothing in the scan says so, and someone has to turn the frames by hand, roll after roll.

`photo-upright` looks at the picture itself and tells how many quarter turns it needs. When it cannot tell, it says so and leaves that frame to you.

It is made for analog film photography, not as a general-purpose library. The model learned from photos made to look like film scans, with grain, color shifts, light leaks and leftover frame edges, many of them in black and white. It was written for **Auto Orient** in [NegPy](https://github.com/marcinz606/NegPy), and other film software is welcome to use it.

## Install

```bash
pip install photo-upright
```

It needs only NumPy, Pillow and ONNX Runtime, and runs on the CPU in [a fraction of a second](#speed).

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
answer.confidence  # 0.77
answer.probs       # (0.07, 0.77, 0.08, 0.08), for 0, 1, 2 and 3 turns
```

* `auto_orient(picture)` takes a Pillow image, or a NumPy `uint8` RGB array of shape `(H, W, 3)`. The picture has to be a positive, so invert a negative first. It does not read the EXIF orientation: the answer is for the pixels as they are.
* `turns_ccw` is 0 to 3 quarter turns counter-clockwise, as `np.rot90` counts them. It is 0 when `unsure` is true.
* `probs` scores each of the four answers, and the scores add up to 1. `confidence` is the highest score. A clear photo gets about 0.8, not 1, and below 0.6 the answer is always `unsure`.
* When it is `unsure`, `np.argmax(answer.probs)` is still its best guess. That was right for 37 of 60 such test photos.
* `download_model(path)` puts the model somewhere else. Then call `auto_orient(picture, model=path)`.

### A roll of film

Strips of film often go into a scanner upside down. `smooth_roll` uses the neighbors of each frame to settle the ones that are nearly sure:

```python
from photo_upright import smooth_roll

answers = smooth_roll([auto_orient(frame) for frame in frames_in_scan_order])
```

## How good it is

| Photos | Right | Not sure | Wrong |
|---|---|---|---|
| **Film** | | | |
| Color negative and slide scans, inverted and cropped by NegPy (113) | 106 | 7 | 0 |
| Other film photos: black-and-white, color negative and slides (414) | 397 | 17 | 0 |
| **Photos from the web** | | | |
| Random ones (3,944) | 79.3% | 20.0% | 0.7% |
| With text (543) | 90.8% | 8.7% | 0.6% |
| People lying down (581) | 95.2% | 4.6% | 0.2% |
| Cats and dogs lying down (236) | 90.7% | 8.1% | 1.3% |

The model never saw these photos in training. The web photos are the harder test: the random ones include drawings, charts and textures that few people would put on film. Sleeping pets, coins and close-ups are the most likely to be turned wrong.

## Speed

On an Apple M4 Pro with 12 cores, on the CPU, without opening the file:

| Photo | Time |
|---|---|
| 1024 × 683 | 0.08 s |
| 12 megapixels | 0.15 s |
| 24 megapixels | 0.22 s |
| 60 megapixels | 0.43 s |

The model takes the same time for every photo; the rest is shrinking the large ones. Each photo uses two threads, and four small ones side by side reach about 28 photos a second. Loading the model adds about 0.06 s to the first photo.

These are medians from [`benchmark.py`](https://github.com/woodychow/photo-upright/blob/main/python/benchmark.py). To time your own computer, run this in a copy of the repository:

```bash
uv run --no-project --python 3.13 --with . python python/benchmark.py
```

## Licence

The code and the model are under the [Apache License 2.0](https://github.com/woodychow/photo-upright/blob/main/LICENSE).

The model was trained on photos from Open Images, Wikimedia Commons, CORD and Poly Haven. Their licences (CC BY, CC0, public domain) all allow commercial use. `orient_credits.csv` in [the model's release](https://github.com/woodychow/photo-upright/releases/tag/model-v0.1.0-alpha) lists the author, page and licence of each photo. It starts from EfficientViT-B1 (Apache 2.0). DINOv2 (Apache 2.0) and deep-image-orientation-detection (MIT) were used in training only.

[`training`](https://github.com/woodychow/photo-upright/tree/main/training) has the training code and describes the model.
