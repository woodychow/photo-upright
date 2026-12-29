"""One picture to a prediction.

The model sees the picture at all four quarter turns at once, as a `(4, 6, 288, 288)` batch. Each view has 6 channels:
    - 0..2 (periphery): the whole picture in a `288x288` letterbox, for the layout of sky, heads, ground and horizon.
    - 3..5 (fovea): the centered 72% square zoomed to `288x288`, for small faces and text.
The four answers are pooled (a C4 Product-of-Experts). Where they contradict each other, or none stands out, the
picture has no clear way up and stays as it is. Never mirrors a picture.
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable, NamedTuple, Optional, Tuple, Union

import numpy as np
from PIL import Image

from photo_upright._model import check_device, find_model, run_model

IMAGE_SIZE = 288
FOVEA_FRACTION = 0.72
MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.28
MAX_DISAGREEMENT = 0.36
DISAGREEMENT_PENALTY = 0.45
MIN_CONTRAST = 0.015

_IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class OrientPrediction(NamedTuple):
    turns_ccw: int  # quarter turns counter-clockwise, as np.rot90 counts them
    confidence: float
    margin: float
    probs: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)
    disagreement: float = 0.0
    # `turns_ccw` is 0 because the model cannot tell, not because the picture is upright.
    unsure: bool = False


def auto_orient(
    picture: Union[Image.Image, np.ndarray],
    *,
    model: str = "lite",
    path: Union[str, os.PathLike, None] = None,
    device: str = "cpu",
    run_logits: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> OrientPrediction:
    """How many quarter turns counter-clockwise (0..3) *picture* needs to stand upright.

    *picture* is a positive, as a Pillow image or a NumPy uint8 RGB array of shape `(H, W, 3)`. An EXIF orientation
    is not read: the answer is for the pixels as they are. *model* is "lite" or "full", and *path* its file, by default
    where `download_model` puts it. *device* is "cpu" or "gpu", which only Macs have been tested with. *run_logits*
    stands in for the model in tests.
    """
    find_model(model)  # a wrong name is an error for a blank picture too
    check_device(device)
    pixels = np.asarray(picture.convert("RGB")) if isinstance(picture, Image.Image) else np.asarray(picture)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"The picture must be an (H, W, 3) uint8 array, not {pixels.shape} {pixels.dtype}")
    prepared = model_input(pixels)
    if prepared is None:
        return OrientPrediction(0, 0.0, 0.0, unsure=True)
    canvas, contrast = prepared
    # A blank picture looks the same at all four turns, so any bias of the model would decide.
    if contrast < MIN_CONTRAST:
        return OrientPrediction(0, 0.25, 0.0, unsure=True)

    views = [np.ascontiguousarray((np.rot90(canvas, k=r) if r else canvas).transpose(2, 0, 1), dtype=np.float32) for r in range(4)]
    batch = np.stack(views, axis=0)
    logits: Any = run_model(batch, model, path, device) if run_logits is None else run_logits(batch)
    return decide(*pool_views(np.asarray(logits, dtype=np.float32)))


def model_input(picture_u8: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    """Build `(288, 288, 6)` foveated input `[periphery_rgb, fovea_rgb]` with even-pixel
    symmetric padding so `rot90` and flips commute to the exact pixel.

    Returns `(canvas, content_std)` or `None` when the image is degenerate.
    """
    h, w = picture_u8.shape[:2]
    if min(h, w) < 8:
        return None
    pil = Image.fromarray(picture_u8)

    # Channels 0..2: even-sized aspect-preserving letterbox (`max(nw, nh) == IMAGE_SIZE`).
    scale = IMAGE_SIZE / max(h, w)
    nw = max(8, min(IMAGE_SIZE, int(round(w * scale / 2.0)) * 2))
    nh = max(8, min(IMAGE_SIZE, int(round(h * scale / 2.0)) * 2))
    resized = np.asarray(pil.resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    content_std = float(resized.std())
    norm_periph = (resized - _IMAGE_MEAN) / _IMAGE_STD
    periphery = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    top = (IMAGE_SIZE - nh) // 2
    left = (IMAGE_SIZE - nw) // 2
    periphery[top : top + nh, left : left + nw] = norm_periph

    # Channels 3..5: high-acuity centered square (`72%` of short side) zoomed to `288 x 288`.
    side = max(8, min(min(h, w), int(round(min(h, w) * FOVEA_FRACTION / 2.0)) * 2))
    cy0 = (h - side) // 2
    cx0 = (w - side) // 2
    fovea_crop = pil.crop((cx0, cy0, cx0 + side, cy0 + side)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    fovea_rgb = np.asarray(fovea_crop, dtype=np.float32) / 255.0
    fovea = (fovea_rgb - _IMAGE_MEAN) / _IMAGE_STD

    return np.concatenate([periphery, fovea], axis=2), content_std


def pool_views(logits: np.ndarray) -> Tuple[np.ndarray, float]:
    """Fold `(4 * M, 4)` logits into `(probs_4, js_disagreement)` where `probs_4` is the C4
    Product-of-Experts distribution and `js_disagreement in [0, 1]` is the normalized
    Jensen-Shannon divergence across the aligned view distributions."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    view_probs = np.exp(log_probs)

    n_views = log_probs.shape[0]
    aligned_p = np.zeros((n_views, 4), dtype=np.float64)
    agg_log = np.zeros(4, dtype=np.float32)
    for idx in range(n_views):
        r = idx % 4
        for j in range(4):
            u = (j + r) % 4
            agg_log[u] += log_probs[idx, j]
            aligned_p[idx, u] = float(view_probs[idx, j])

    agg_log /= float(n_views)
    agg_shift = agg_log - agg_log.max()
    probs = np.exp(agg_shift)
    probs = (probs / probs.sum()).astype(np.float32)

    mean_p = aligned_p.mean(axis=0)
    h_mean = -float(np.sum(mean_p * np.log(np.clip(mean_p, 1e-12, 1.0))))
    h_views = -float(np.mean(np.sum(aligned_p * np.log(np.clip(aligned_p, 1e-12, 1.0)), axis=1)))
    js_norm = float(np.clip((h_mean - h_views) / math.log(4.0), 0.0, 1.0))
    return probs, js_norm


def decide(probs: np.ndarray, disagreement: float = 0.0) -> OrientPrediction:
    """The most likely way up, or an unsure prediction when it does not pass the gates."""
    p = np.asarray(probs, dtype=np.float32)
    order = np.argsort(-p)
    best = int(order[0])
    conf = float(p[best])
    margin = float(p[best] - p[int(order[1])])
    eff_conf = conf * (1.0 - DISAGREEMENT_PENALTY * float(disagreement))
    tup = (float(p[0]), float(p[1]), float(p[2]), float(p[3]))
    if disagreement > MAX_DISAGREEMENT or eff_conf < MIN_CONFIDENCE or margin < MIN_MARGIN:
        return OrientPrediction(0, conf, margin, tup, float(disagreement), unsure=True)
    return OrientPrediction(best, conf, margin, tup, float(disagreement))
