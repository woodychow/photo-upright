"""Train and export NegPy's 4-way upright orientation classifier for Auto Orient.

Run `prepare_orient_corpus.py` first: it collects the photos.
Fine-tunes `FoveatedD4OrientNet` (~5.06M parameters, ~9.8 MB as a fused float16 ONNX graph) to
predict how many 90-degree counter-clockwise turns k in {0, 1, 2, 3} a cropped positive needs.
`README.md` describes the network, the loss and the data.

How a run is judged:
    - After each segment the model is measured on photos by photographers it never trained on,
      turned into synthetic negatives and put through NegPy's own conversion.
    - The best segment is the one with the fewest wrong turns at the coverage of the model that
      ships today, not the one with the best plain accuracy.
    - These photos choose and calibrate the model, so its published numbers have to come from others.

A run writes a checkpoint after every segment. Start it again with the same `--run` to carry on.
`--start-from <run>` trains a finished run further, for example after adding photos of a kind it
gets wrong. The finished run is measured first and stays the best one until a segment beats it.

Usage, from a NegPy checkout:
    uv run --with torch --with timm --with onnx --with onnxscript \\
        python <this folder>/train_orient_model.py --work-dir <folder> --run v5 --out <new.onnx>
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os
import pathlib
import random
import time
from typing import NamedTuple, Optional
import zlib

import negpy_core
import numpy as np
from PIL import Image, ImageFilter

from negpy.features.geometry import orient
from negpy.features.geometry.models import GeometryConfig
from negpy.features.process.models import ProcessMode
from photo_upright import _predict as inference
from photo_upright._model import MODELS
from orient_lettering import SCRIPTS, Lettering, plain_background

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # ONNX Runtime sends usage data to Microsoft otherwise


BACKBONE_NAME = "efficientvit_b1.r288_in1k"
DINO_TEACHER_NAME = "vit_small_patch14_dinov2.lvd142m"
IMAGE_SIZE = inference.IMAGE_SIZE
LUMA_WEIGHTS = np.array((0.2974, 0.6273, 0.0753), dtype=np.float32)
C41_BASE_DENSITY = np.array((0.18, 0.48, 0.78), dtype=np.float32)
VAL_CONDITIONS = ("color", "bw", "tight")
UNIFORM = np.full(4, 0.25, dtype=np.float32)
LABEL = np.array((0.985, 0.005, 0.005, 0.005), dtype=np.float32)  # how sure to be of a recorded rotation
# Generated pictures per pass. The scripts with few real photos get the most.
GENERATED = {
    **{"latin": 1250, "japanese": 1500, "chinese": 1000, "chinese_trad": 750, "korean": 1500, "cyrillic": 500},
    **{"arabic": 30, "thai": 75, "hindi": 100, "greek": 100, "hebrew": 100},
}


class Corpus(NamedTuple):
    """Rows of `index.tsv` for one split. `target` is the probability of each turn for the stored, upright photo."""

    keys: list[str]
    source: np.ndarray
    lettering: np.ndarray  # photos with text in them, which must not be mirrored
    offset: np.ndarray
    length: np.ndarray
    teacher: np.ndarray
    target: np.ndarray


def soft_target(source: str, teacher: np.ndarray) -> np.ndarray:
    """Blend the recorded rotation with the teacher's opinion.

    The recorded rotation is the truth, but some photos have no clear way up and a few labels
    are wrong. Where the teacher is lost or disagrees, the target is a little less certain.
    It is only a little, because the teacher makes the same mistakes this model should unlearn:
    it cannot read, and it likes heads at the top. Lettering is therefore taught without it.
    """
    if source in ("texture", "unclear"):  # "unclear": looked at, and it has no clear way up
        return UNIFORM
    # The teacher likes heads at the top, so lying people and pets are taught without it too.
    if source.startswith(("text", "lying")) or source in (
        "receipt",
        "hard",
    ):  # "hard": the shipped model was not sure, and someone checked the doubtful ones
        q = LABEL
    elif int(teacher.argmax()) == 0:
        q = 0.35 * teacher + 0.65 * LABEL
    elif float(teacher.max()) <= 0.5:
        q = 0.30 * UNIFORM + 0.70 * LABEL
    else:
        q = 0.15 * UNIFORM + 0.85 * LABEL
    return (q / q.sum()).astype(np.float32)


def _listed(path: pathlib.Path) -> set[str]:
    return set(path.read_text(encoding="utf-8").split()) if path.is_file() else set()


def load_corpus(work_dir: pathlib.Path, split: str) -> Corpus:
    """One split. Two optional lists of ids refine it: photos with text in them, and photos to leave out."""
    with_text, left_out = _listed(work_dir / "lists" / "with_text.txt"), _listed(work_dir / "lists" / "left_out.txt")
    rows = [line.split("\t") for line in (work_dir / "index.tsv").read_text(encoding="utf-8").splitlines()]
    rows = sorted(r for r in rows if len(r) == 11 and r[1] == split and r[0] not in left_out)
    teacher = np.array([r[7:11] for r in rows], dtype=np.float32)
    return Corpus(
        keys=[r[0] for r in rows],
        source=np.array([r[2] for r in rows]),
        lettering=np.array([r[2].startswith("text") or r[2] == "receipt" or r[0] in with_text for r in rows]),
        offset=np.array([int(r[3]) for r in rows], dtype=np.int64),
        length=np.array([int(r[4]) for r in rows], dtype=np.int64),
        teacher=teacher,
        target=np.stack([soft_target(r[2], q) for r, q in zip(rows, teacher)]),
    )


def read_photo(fd: int, corpus: Corpus, i: int) -> Image.Image:
    return Image.open(io.BytesIO(os.pread(fd, int(corpus.length[i]), int(corpus.offset[i])))).convert("RGB")


def _tilt(im: Image.Image, rng: random.Random) -> Image.Image:
    """Turn the photo a few degrees, like a hand-held shot or a crooked scan, and cut off the empty corners."""
    angle = max(-9.0, min(9.0, rng.gauss(0.0, 3.5)))
    w, h = im.size
    s, c = abs(math.sin(math.radians(angle))), math.cos(math.radians(angle))
    keep = min(w / (w * c + h * s), h / (h * c + w * s))
    cw, ch = int(w * keep), int(h * keep)
    x, y = (w - cw) // 2, (h - ch) // 2
    return im.rotate(angle, Image.Resampling.BICUBIC).crop((x, y, x + cw, y + ch))


def _balanced_aspect_crop(im: Image.Image, rng: random.Random) -> tuple[Image.Image, float]:
    """Crop to a random film format (`1:1` to `2.6:1`), landscape and portrait equally often, so the
    letterbox bars never hint at the answer. Returns the crop and its zoom; a third are tight crops."""
    w, h = im.size
    p = rng.random()
    ratio = rng.uniform(1.0, 1.55) if p < 0.65 else rng.uniform(1.35, 1.85) if p < 0.87 else rng.uniform(1.85, 2.60)
    aspect_wh = ratio if rng.random() < 0.5 else 1.0 / ratio
    if w / h >= aspect_wh:
        ch, cw = h, max(24, min(w, int(round(h * aspect_wh))))
    else:
        cw, ch = w, max(24, min(h, int(round(w / aspect_wh))))
    zoom = rng.uniform(0.52, 0.88) if rng.random() < 0.33 else rng.uniform(0.88, 1.0)
    cw, ch = max(24, int(round(cw * zoom))), max(24, int(round(ch * zoom)))
    x, y = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
    return im.crop((x, y, x + cw, y + ch)), zoom


def _framed(im: Image.Image, rng: random.Random) -> tuple[Image.Image, float]:
    return _balanced_aspect_crop(_tilt(im, rng) if rng.random() < 0.35 else im, rng)


def _edge_slice(side: int, depth: int) -> tuple[slice, slice]:
    near, every = slice(None, depth), slice(None)
    far = slice(-depth, None)
    return ((near, every), (far, every), (every, near), (every, far))[side]


def _film_augment(arr_u8: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Make an upright photo look like a converted film scan. Returns an 8-bit positive."""
    if rng.random() < 0.24:
        blurred = Image.fromarray(np.ascontiguousarray(arr_u8)).filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.15)))
        arr_u8 = np.asarray(blurred)
    arr = arr_u8.astype(np.float32) / 255.0

    if rng.random() < 0.55:
        # Expose a negative, then invert it with NegPy's own stretch.
        scene = np.power(np.clip(arr, 1e-4, 1.0), np.float32(rng.uniform(1.7, 2.4)))
        span = np.array([rng.uniform(0.95, 1.45) for _ in range(3)], dtype=np.float32)
        mask = np.array([rng.uniform(0.75, 0.95), rng.uniform(0.45, 0.68), rng.uniform(0.25, 0.48)], dtype=np.float32)
        flare = np.float32(rng.uniform(0.002, 0.015))
        trans = np.ascontiguousarray(np.clip(np.power(10.0, -(0.18 + span * scene)) * mask + flare, 1e-4, 1.0), dtype=np.float32)
        arr = negpy_core.log_stretch_u8(trans).astype(np.float32) / 255.0
    elif rng.random() < 0.70:
        gamma = rng.uniform(0.68, 1.48)
        arr = np.power(np.clip(arr, 1e-4, 1.0), np.array([gamma * rng.uniform(0.90, 1.10) for _ in range(3)], dtype=np.float32))
    if rng.random() < 0.18:  # thin or dense frames
        arr = np.power(np.clip(arr, 1e-4, 1.0), np.float32(rng.uniform(0.45, 0.7) if rng.random() < 0.3 else rng.uniform(1.5, 2.6)))
    if rng.random() < 0.45:
        lift = rng.uniform(0.0, 0.09)
        arr = lift + (rng.uniform(0.88, 1.0) - lift) * arr

    is_bw = rng.random() < 0.40
    if is_bw:
        arr = np.repeat((arr @ LUMA_WEIGHTS)[:, :, None], 3, axis=2)
    h, w = arr.shape[:2]

    if rng.random() < 0.18:  # light leak from one edge
        side = rng.randint(0, 3)
        depth = max(4, int(round((h if side < 2 else w) * rng.uniform(0.12, 0.35))))
        ramp = np.linspace(1.0, 0.0, depth, dtype=np.float32) ** 2
        ramp = ramp[::-1] if side % 2 else ramp
        tint = np.array([1.0, 1.0, 1.0] if is_bw else [1.0, rng.uniform(0.25, 0.55), rng.uniform(0.02, 0.18)], dtype=np.float32)
        arr[_edge_slice(side, depth)] += (ramp[:, None, None] if side < 2 else ramp[None, :, None]) * tint * rng.uniform(0.12, 0.38)
    if rng.random() < 0.32:  # leftover rebate or light table
        for _ in range(rng.randint(1, 2)):
            side = rng.randint(0, 3)
            depth = max(1, int(round((h if side < 2 else w) * rng.uniform(0.01, 0.04))))
            arr[_edge_slice(side, depth)] = rng.uniform(0.0, 0.05) if rng.random() < 0.6 else rng.uniform(0.93, 1.0)
    if rng.random() < 0.60:  # grain, sometimes as coarse as pushed film
        sigma = rng.uniform(0.05, 0.16) if rng.random() < 0.25 else rng.uniform(0.008, 0.050)
        shape = (h, w, 1) if (is_bw or rng.random() < 0.5) else (h, w, 3)
        arr = arr + np_rng.normal(0.0, sigma, size=shape).astype(np.float32)
    return (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


class TrainingViews:
    """One augmented photo per position in `order`, as the `(6, 288, 288)` network input and its target."""

    def __init__(
        self, pack: pathlib.Path, corpus: Corpus, order: np.ndarray, first_position: int, seed: int, letters: Optional[Lettering] = None
    ) -> None:
        self.pack, self.corpus, self.order, self.first_position, self.seed = str(pack), corpus, order, first_position, seed
        self.letters, self.textures = letters, np.flatnonzero(corpus.source == "texture")
        self._fd: Optional[int] = None

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, pos: int):
        import torch

        if self._fd is None:
            self._fd = os.open(self.pack, os.O_RDONLY)
        i = int(self.order[pos])
        seed = (self.seed * 1_000_003 + (self.first_position + pos) * 7919) & 0xFFFFFFFF
        rng, np_rng = random.Random(seed), np.random.default_rng(seed)

        generated = i - len(self.corpus.keys)
        if generated >= 0:
            im, q = self._generate(SCRIPTS[generated], rng)
        else:
            im, zoom = _framed(read_photo(self._fd, self.corpus, i), rng)
            q = self.corpus.target[i].copy()
            if zoom < 0.75:  # part of the evidence was just cut away
                q = 0.88 * q + 0.12 * UNIFORM
        # The app reads a 512 px plane, and a frame may fill only part of it.
        edge = rng.randint(300, orient.ORIENT_PREVIEW_EDGE)
        if max(im.size) > edge:
            im.thumbnail((edge, edge), Image.Resampling.BICUBIC)
        # Mirrored letters are not letters: a "b" would become a "d", which is a "p" upside down.
        if generated < 0 and not self.corpus.lettering[i] and rng.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            q = q[[0, 3, 2, 1]]
        prepared = inference.model_input(_film_augment(np.asarray(im), rng, np_rng))
        assert prepared is not None
        return torch.from_numpy(as_input(prepared[0])), torch.from_numpy((q / q.sum()).astype(np.float32))

    def _generate(self, script: str, rng: random.Random) -> tuple[Image.Image, np.ndarray]:
        assert self.letters is not None and self._fd is not None
        kind, background = rng.random(), None
        if kind < 0.35 and len(self.textures):
            background = plain_background(read_photo(self._fd, self.corpus, int(rng.choice(self.textures))), rng, texture=True)
        elif kind < 0.80:
            background = plain_background(read_photo(self._fd, self.corpus, rng.randrange(len(self.corpus.keys))), rng, texture=False)
        picture = self.letters.picture(script, rng, background)
        ink = lambda im: float(np.asarray(im.getchannel("A"), np.float32).sum())  # noqa: E731
        for _ in range(8):  # a picture that lost its letters says nothing about the way up
            im, _zoom = _framed(picture, rng)
            if ink(im) > 0.6 * ink(picture):
                return im.convert("RGB"), LABEL.copy()
        return im.convert("RGB"), UNIFORM.copy()


def as_input(canvas: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)


def four_views(x):
    """`(N, 6, S, S)` inputs to `(4 * N, 6, S, S)`, each followed by its three counter-clockwise turns."""
    import torch

    return torch.stack([torch.rot90(x, k=r, dims=(2, 3)) for r in range(4)], dim=1).flatten(0, 1)


def validation_positives(im: Image.Image, key: str) -> list[np.ndarray]:
    """The photo as three frames converted by NegPy: color negative, dark grainy B&W, and a tight color crop."""
    y = np.asarray(im, np.float32) / 255.0
    geo = GeometryConfig()
    color = orient.prepare_orient_positive((10.0 ** -(C41_BASE_DENSITY + 1.2 * y)).astype(np.float32), geo, ProcessMode.C41.value)
    gray = np.repeat((y @ LUMA_WEIGHTS)[..., None], 3, 2)
    bw = orient.prepare_orient_positive((10.0 ** -(0.12 + 1.35 * gray)).astype(np.float32), geo, ProcessMode.BW.value)
    grain = np.random.default_rng(zlib.crc32(key.encode())).normal(0, 30, bw.shape[:2])[..., None]
    bw = np.clip(255 * (bw / 255.0) ** 2 + grain, 0, 255).astype(np.uint8)
    h, w = color.shape[:2]
    tight = np.ascontiguousarray(color[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)])
    return [color, bw, tight]


class ValidationViews:
    """Every validation photo in every condition, cached on disk as 8-bit positives."""

    def __init__(self, cache: pathlib.Path) -> None:
        self.data = str(cache / "val.bin")
        self.table = np.load(cache / "val.npy")  # offset, height, width; one row per photo and condition

    @classmethod
    def build(cls, work_dir: pathlib.Path, corpus: Corpus) -> ValidationViews:
        cache = work_dir / f"val_cache_{len(corpus.keys)}"
        if not (cache / "val.npy").is_file():
            cache.mkdir(exist_ok=True)
            fd = os.open(work_dir / "images.bin", os.O_RDONLY)
            rows, offset = [], 0
            with ThreadPoolExecutor(6) as pool, open(cache / "val.bin", "wb") as out:
                for frames in pool.map(lambda i: validation_positives(read_photo(fd, corpus, i), corpus.keys[i]), range(len(corpus.keys))):
                    for f in frames:
                        rows.append((offset, *f.shape[:2]))
                        offset += out.write(f.tobytes())
            os.close(fd)
            np.save(cache / "val.npy", np.array(rows, dtype=np.int64))
        return cls(cache)

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, i: int) -> np.ndarray:
        offset, h, w = (int(v) for v in self.table[i])
        with open(self.data, "rb") as f:
            f.seek(offset)
            frame = np.frombuffer(f.read(h * w * 3), dtype=np.uint8).reshape(h, w, 3)
        prepared = inference.model_input(frame)
        return as_input(prepared[0] if prepared else np.zeros((IMAGE_SIZE, IMAGE_SIZE, 6), dtype=np.float32))


def decide(logits: np.ndarray, tau: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """The package's pooling and gates for a batch: `(N, 4, 4)` logits to `(turns, acted)`."""
    z = logits.astype(np.float64) / tau
    z -= z.max(axis=-1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    views, turns = np.arange(4)[:, None], np.arange(4)[None, :]
    log_p = log_p[:, views, (turns - views) % 4]  # line up what each rotated view says about the same turn
    pooled = log_p.mean(axis=1)
    pooled -= pooled.max(axis=-1, keepdims=True)
    probs = np.exp(pooled) / np.exp(pooled).sum(axis=-1, keepdims=True)

    p = np.exp(log_p)
    mean = p.mean(axis=1)
    entropy = lambda v: -np.sum(v * np.log(np.clip(v, 1e-12, 1.0)), axis=-1)  # noqa: E731
    disagreement = np.clip((entropy(mean) - entropy(p).mean(axis=1)) / math.log(4.0), 0.0, 1.0)
    top = np.sort(probs, axis=-1)
    acted = (
        (disagreement <= inference.MAX_DISAGREEMENT)
        & (top[:, -1] * (1.0 - inference.DISAGREEMENT_PENALTY * disagreement) >= inference.MIN_CONFIDENCE)
        & (top[:, -1] - top[:, -2] >= inference.MIN_MARGIN)
    )
    return probs.argmax(axis=-1), acted


def check_decide_matches_package(logits: np.ndarray) -> None:
    turns, acted = decide(logits)
    for z, t, a in zip(logits, turns, acted):
        app = inference.decide(*inference.pool_views(z))
        if app.unsure == bool(a) or (a and app.turns_ccw != t):
            raise RuntimeError("The training gates no longer match photo_upright/_predict.py")


class Rates(NamedTuple):
    acted: np.ndarray  # share of frames turned, per condition
    wrong: np.ndarray  # share of frames turned the wrong way, per condition


def rates(logits: np.ndarray, keep: np.ndarray, tau: float = 1.0) -> Rates:
    """`logits` is `(photos, conditions, 4, 4)`. Stored photos are upright, so any turn but 0 is wrong."""
    turns, acted = decide(logits[keep].reshape(-1, 4, 4), tau)
    shape = (-1, len(VAL_CONDITIONS))
    return Rates(acted.reshape(shape).mean(axis=0), (acted & (turns != 0)).reshape(shape).mean(axis=0))


TAUS = np.geomspace(0.2, 6.0, 137)


def wrong_at_coverage(logits: np.ndarray, keep: np.ndarray, coverage: float) -> float:
    """Share of wrong turns once the temperature is low enough to turn `coverage` of the frames.

    Infinite if no temperature gets there. A weak model turns only its easiest frames, and judging
    it on those would make it look better than a good one.
    """
    previous: Optional[Rates] = None
    for tau in TAUS[::-1]:  # from cautious to bold
        r = rates(logits, keep, float(tau))
        if r.acted.mean() >= coverage:
            if previous is None:
                return float(r.wrong.mean())
            low, high = previous.acted.mean(), r.acted.mean()
            share = (coverage - low) / max(1e-12, high - low)
            return float(previous.wrong.mean() + share * (r.wrong.mean() - previous.wrong.mean()))
        previous = r
    return math.inf


def calibrate(logits: np.ndarray, keep: np.ndarray, shipped: Rates) -> float:
    """The temperature halfway between two limits, both set by the shipped model.

    The cautious limit turns as many frames as it does. The bold limit is the last one that turns no
    more frames the wrong way in any look. Halfway, whatever the new model gained is split between
    fewer wrong turns and fewer frames left alone.
    """
    by_tau = [(float(tau), rates(logits, keep, float(tau))) for tau in TAUS]
    cautious = [tau for tau, r in by_tau if np.all(r.acted >= shipped.acted)]
    bold = [tau for tau, r in by_tau if np.all(r.wrong <= shipped.wrong)]
    if cautious and bold and min(bold) <= max(cautious):
        print(f"As willing as the shipped model at {max(cautious):.3f}, as often wrong at {min(bold):.3f}", flush=True)
        return math.sqrt(max(cautious) * min(bold))
    print("No temperature beats the shipped model in every look; matching its coverage instead", flush=True)
    return min(by_tau, key=lambda x: abs(x[1].acted.mean() - shipped.acted.mean()))[0]


def describe(r: Rates) -> str:
    return " | ".join(f"{c}: unsure {1 - a:.1%} wrong {w:.2%}" for c, a, w in zip(VAL_CONDITIONS, r.acted, r.wrong))


def _export_fp16_fused_onnx(model_cpu: object, out_path: pathlib.Path) -> None:
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper, numpy_helper

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_path.with_suffix(".raw.onnx")
    fused_path = out_path.with_suffix(".fused.onnx")
    dummy = torch.zeros(4, 6, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    try:
        torch.onnx.export(
            model_cpu,  # type: ignore[arg-type]
            (dummy,),
            str(raw_path),
            input_names=["pixel_values"],
            output_names=["logits"],
            dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(fused_path)
        ort.InferenceSession(str(raw_path), sess_options=so, providers=["CPUExecutionProvider"])

        model = onnx.load(str(fused_path))
        graph = model.graph
        consumers: dict[str, list[onnx.NodeProto]] = {}
        for node in graph.node:
            for inp_name in node.input:
                consumers.setdefault(inp_name, []).append(node)

        new_initializers = []
        cast_nodes = []
        for init in graph.initializer:
            if init.data_type == TensorProto.FLOAT:
                arr = numpy_helper.to_array(init)
                if arr.size >= 256 and init.name in consumers:
                    fp16_name = f"{init.name}_fp16"
                    new_initializers.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
                    cast_nodes.append(
                        helper.make_node("Cast", inputs=[fp16_name], outputs=[init.name], to=TensorProto.FLOAT, name=f"Cast_{init.name}")
                    )
                    continue
            new_initializers.append(init)

        del graph.initializer[:]
        graph.initializer.extend(new_initializers)
        all_nodes = cast_nodes + list(graph.node)
        del graph.node[:]
        graph.node.extend(all_nodes)
        onnx.checker.check_model(model)
        onnx.save(model, str(out_path))
    finally:
        for tmp in (raw_path, fused_path):
            if tmp.exists():
                tmp.unlink()


def train_and_export(args: argparse.Namespace) -> None:
    import onnxruntime as ort
    import timm
    from timm.utils import ModelEmaV3
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    work_dir, seed = args.work_dir, args.seed
    run_dir = work_dir / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train, val = load_corpus(work_dir, "train"), load_corpus(work_dir, "val")
    val_views = ValidationViews.build(work_dir, val)
    n_photos = len(val.keys)

    # What the shipped model does on the same frames is the yardstick for every segment.
    shipped_cache = run_dir / "shipped_logits.npy"
    if not shipped_cache.is_file():
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        views_of = lambda i: four_views(torch.from_numpy(val_views[i][None])).numpy()  # noqa: E731
        shipped_session = ort.InferenceSession(str(args.shipped), sess_options=opts, providers=["CPUExecutionProvider"])
        with ThreadPoolExecutor(5) as pool:
            out = list(pool.map(lambda i: shipped_session.run(None, {"pixel_values": views_of(i)})[0], range(len(val_views))))
        np.save(shipped_cache, np.stack(out).reshape(n_photos, len(VAL_CONDITIONS), 4, 4))
    shipped_logits = np.load(shipped_cache)
    if str(args.shipped) == orient.orient_model_path():
        shipped_logits = shipped_logits / MODELS["lite"].temperature  # as the package reads that file
    check_decide_matches_package(shipped_logits[:200].reshape(-1, 4, 4))

    # A label that both the teacher and the shipped model contradict in the same way is most likely wrong.
    # Not with people lying down or lettering, where both tend to make the same mistake.
    turns, acted = decide(shipped_logits[:, 0])
    parts_of_val = {
        "lying down": val.source == "lying",
        "pets": val.source == "lying-pet",
        "lettering": np.char.startswith(val.source, "text"),
    }
    parts_of_val = {name: mask for name, mask in parts_of_val.items() if mask.any()}
    keep = ~(acted & (turns != 0) & (val.teacher.argmax(axis=1) == turns)) | (val.source != "photo")
    shipped = rates(shipped_logits, keep)
    coverage = float(shipped.acted.mean())
    print(f"{len(train.keys)} training photos, {int(keep.sum())} of {n_photos} validation photos", flush=True)
    print(f"Shipped model   {describe(shipped)}", flush=True)
    for name, mask in parts_of_val.items():
        print(f"  {name:<14}{describe(rates(shipped_logits, mask))}", flush=True)

    class FoveatedD4OrientNet(nn.Module):
        def __init__(self, drop_path_rate: float = 0.15) -> None:
            super().__init__()
            kw: dict = {"features_only": True, "out_indices": (-2, -1)}
            try:
                b3 = timm.create_model(BACKBONE_NAME, pretrained=True, drop_path_rate=drop_path_rate, **kw)
                b6 = timm.create_model(BACKBONE_NAME, pretrained=False, in_chans=6, drop_path_rate=drop_path_rate, **kw)
            except TypeError:
                b3 = timm.create_model(BACKBONE_NAME, pretrained=True, **kw)
                b6 = timm.create_model(BACKBONE_NAME, pretrained=False, in_chans=6, **kw)
            sd3, sd6 = b3.state_dict(), b6.state_dict()
            for k, v in sd3.items():
                if sd6[k].shape == v.shape:
                    sd6[k].copy_(v)
                elif v.ndim == 4 and v.shape[1] == 3 and sd6[k].shape[1] == 6:
                    sd6[k][:, :3] = v * 0.65
                    sd6[k][:, 3:] = v * 0.35
            b6.load_state_dict(sd6)
            self.backbone = b6

            with torch.no_grad():
                p4, p5 = self.backbone(torch.zeros(1, 6, IMAGE_SIZE, IMAGE_SIZE))
            c4, c5, h4, h5 = int(p4.shape[1]), int(p5.shape[1]), int(p4.shape[2]), int(p5.shape[2])

            self.lat4 = nn.Sequential(nn.Conv2d(c4, 72, kernel_size=1, bias=False), nn.BatchNorm2d(72))
            self.lat5 = nn.Sequential(nn.Conv2d(c5, 72, kernel_size=1, bias=False), nn.BatchNorm2d(72))
            self.act = nn.Hardswish(inplace=True)
            self.h4 = h4
            self.h5 = h5

            # Mirror-symmetric pools on P4 (18x18: [0:6],[6:12],[12:18] and [0:10],[8:18]) and P5 (9x9: [0:3],[3:6],[6:9] and [0:5],[4:9])
            self.p4_avg3 = nn.AvgPool2d(kernel_size=6, stride=6)
            self.p4_max2 = nn.MaxPool2d(kernel_size=10, stride=8)
            self.p5_avg3 = nn.AvgPool2d(kernel_size=3, stride=3)
            self.p5_max2 = nn.MaxPool2d(kernel_size=5, stride=4)

            in_dim = 72 * (9 + 4 + 9 + 4)
            self.mlp = nn.Sequential(
                nn.Dropout(p=0.30),
                nn.Linear(in_dim, 208),
                nn.Hardswish(inplace=True),
                nn.Dropout(p=0.15),
                nn.Linear(208, 4),
            )

        def forward_with_l5(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            p4, p5 = self.backbone(x)
            l5 = self.lat5(p5)
            l4 = self.lat4(p4)
            fused = self.act(l4 + F.interpolate(l5, size=(self.h4, self.h4), mode="nearest"))
            l5_act = self.act(l5)

            g1 = self.p4_avg3(fused)
            g2 = self.p4_max2(fused)
            g3 = self.p5_avg3(l5_act)
            g4 = self.p5_max2(l5_act)

            raw_vec = torch.cat([g1.flatten(1), g2.flatten(1), g3.flatten(1), g4.flatten(1)], dim=1)
            mir_vec = torch.cat(
                [
                    torch.flip(g1, dims=[3]).flatten(1),
                    torch.flip(g2, dims=[3]).flatten(1),
                    torch.flip(g3, dims=[3]).flatten(1),
                    torch.flip(g4, dims=[3]).flatten(1),
                ],
                dim=1,
            )
            z_raw = self.mlp(raw_vec)
            z_mir = self.mlp(mir_vec)
            # Exact D4 horizontal-reflection symmetry: u(flip_x) = (-u) % 4 -> [0, 3, 2, 1]
            z_mir_perm = torch.stack([z_mir[:, 0], z_mir[:, 3], z_mir[:, 2], z_mir[:, 1]], dim=1)
            return 0.5 * (z_raw + z_mir_perm), l5_act

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.forward_with_l5(x)[0]

    auto = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(args.device or auto)
    model = FoveatedD4OrientNet(drop_path_rate=0.15).to(device)
    # Only used in training, and kept out of `model` so it never reaches the export.
    dino_proj = nn.Conv2d(72, 384, kernel_size=1).to(device)
    dino_teacher = timm.create_model(DINO_TEACHER_NAME, pretrained=True, dynamic_img_size=True).to(device).eval()
    for p in dino_teacher.parameters():
        p.requires_grad_(False)
    n_prefix = dino_teacher.num_prefix_tokens
    ema = ModelEmaV3(model, decay=0.998, use_warmup=True, device=device)
    print(f"Training {sum(p.numel() for p in model.parameters()):,} parameters on {device}", flush=True)

    # One long shuffled list of photos, cut into segments. A position always gives the same photo and
    # the same augmentation, so a resumed run sees exactly what an uninterrupted one would.
    # Numbers past the last photo stand for a generated picture in one of the scripts.
    lettering = Lettering(args.fonts) if args.fonts else None
    photos = np.concatenate(
        [
            np.arange(len(train.keys)),
            np.repeat(np.flatnonzero(np.char.startswith(train.source, "lying")), args.repeat_lying - 1),
            np.repeat(np.flatnonzero(np.char.startswith(train.source, "text-")), args.repeat_scripts - 1),
            np.repeat(np.flatnonzero(train.source == "hard"), args.repeat_hard - 1),
            *(np.full(GENERATED[s], len(train.keys) + SCRIPTS.index(s)) for s in (lettering.scripts() if lettering else ())),
        ]
    )
    n = len(photos)
    passes = [photos[np.random.default_rng((seed, k)).permutation(n)] for k in range(math.ceil(args.passes))]
    order = np.concatenate(passes)[: int(args.passes * n)]
    if args.limit:
        order = order[: args.limit]
    batch, accum = args.batch_size, max(1, 32 // args.batch_size)
    segment_len = len(order) // args.segments // (batch * accum) * (batch * accum)
    total_updates = args.segments * segment_len // (batch * accum)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 2.8e-4, "weight_decay": 1e-2},
            {"params": [*model.lat4.parameters(), *model.lat5.parameters()], "lr": 8.5e-4, "weight_decay": 1e-2},
            {"params": model.mlp.parameters(), "lr": 8.5e-4, "weight_decay": 1e-2},
            {"params": dino_proj.parameters(), "lr": 1.0e-3, "weight_decay": 1e-4},
        ]
    )
    for group in optimizer.param_groups:
        group["lr"] *= args.lr_scale
    warmup = max(1, int(0.03 * total_updates))

    def lr_factor(update: int) -> float:
        if update < warmup:
            return (update + 1) / warmup
        done = (update - warmup) / max(1, total_updates - warmup)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, done)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    align_idx = torch.tensor([[(u - r) % 4 for u in range(4)] for r in range(4)], dtype=torch.long, device=device)
    shift_idx = torch.tensor([[(j + r) % 4 for j in range(4)] for r in range(4)], dtype=torch.long, device=device)

    def _equivariant_loss(logits_b44: torch.Tensor, q_b4: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits_b44, dim=-1)
        idx_align = align_idx.unsqueeze(0).expand(logits_b44.size(0), -1, -1)
        aligned_log_p = torch.gather(log_p, 2, idx_align)
        mean_log_p = aligned_log_p.mean(dim=1)
        log_p_eq = F.log_softmax(mean_log_p, dim=-1)
        p_eq_detached = log_p_eq.detach().exp()

        loss_ens = F.kl_div(log_p_eq, q_b4, reduction="batchmean")

        idx_shift = shift_idx.unsqueeze(0).expand(logits_b44.size(0), -1, -1)
        q_views = torch.gather(q_b4.unsqueeze(1).expand(-1, 4, -1), 2, idx_shift)
        p_eq_views = torch.gather(p_eq_detached.unsqueeze(1).expand(-1, 4, -1), 2, idx_shift)

        loss_views = F.kl_div(log_p.reshape(-1, 4), q_views.reshape(-1, 4), reduction="batchmean")
        loss_cons = F.kl_div(log_p.reshape(-1, 4), p_eq_views.reshape(-1, 4), reduction="batchmean")
        return 0.55 * loss_ens + 0.30 * loss_views + 0.15 * loss_cons

    val_loader_args = {"batch_size": 24, "num_workers": 4, "shuffle": False}

    def validation_logits(net: nn.Module) -> np.ndarray:
        net.eval()
        out = []
        with torch.no_grad():
            for views in DataLoader(val_views, **val_loader_args):  # type: ignore[arg-type]
                out.append(net(four_views(views.to(device))).float().cpu().numpy().reshape(-1, 4, 4))
        return np.concatenate(out).reshape(n_photos, len(VAL_CONDITIONS), 4, 4)

    def part_notes(logits: np.ndarray) -> str:
        """Wrong turns on the hard kinds of photo, at the shipped model's coverage of each."""
        out = ""
        for name, mask in parts_of_val.items():
            target = float(rates(shipped_logits, mask).acted.mean())
            out += f", {name} {wrong_at_coverage(logits, mask, target):.2%} at {target:.1%}"
        return out

    last, best = run_dir / "last.pt", run_dir / "best.pt"
    parts = {"model": model, "ema": ema.module, "dino_proj": dino_proj, "optimizer": optimizer, "scheduler": scheduler}
    start, best_wrong, history = 0, math.inf, []
    if last.is_file():
        state = torch.load(last, map_location=device, weights_only=False)
        if state["plan"] != (len(order), args.segments, batch, seed):
            raise SystemExit(f"{last} belongs to a run with other settings. Use another --run name.")
        for name, part in parts.items():
            part.load_state_dict(state[name])
        start, best_wrong, history = state["segment"], state["best_wrong"], state["history"]
        print(f"Carrying on after segment {start}", flush=True)
    elif args.start_from:
        earlier = work_dir / "runs" / args.start_from
        weights = torch.load(earlier / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(weights)
        ema.module.load_state_dict(weights)
        dino_proj.load_state_dict(torch.load(earlier / "last.pt", map_location=device, weights_only=False)["dino_proj"])
        logits_np = validation_logits(model)
        best_wrong = wrong_at_coverage(logits_np, keep, coverage)
        torch.save(model.state_dict(), best)
        print(
            f"Starting from {args.start_from}, {best_wrong:.2%} wrong turns at a coverage of {coverage:.1%}{part_notes(logits_np)}",
            flush=True,
        )

    update = start * segment_len // (batch * accum)
    for segment in range(start, args.segments):
        first = segment * segment_len
        views_ds = TrainingViews(work_dir / "images.bin", train, order[first : first + segment_len], first, seed, lettering)
        loader = DataLoader(views_ds, batch_size=batch, num_workers=args.workers, shuffle=False, prefetch_factor=4)  # type: ignore[arg-type]
        model.train()
        started, loss_sum = time.time(), 0.0
        for step, (upright, q) in enumerate(loader, 1):
            upright, q = upright.to(device), q.to(device)
            size = upright.size(0)
            # DINOv2 looks at the upright letterbox view, on a 16x16 grid of patches.
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type != "cpu"):
                small = F.interpolate(upright[:, :3], size=(224, 224), mode="bilinear", align_corners=False)
                tokens = dino_teacher.forward_features(small)
            patches = tokens[:, n_prefix:, :].float().transpose(1, 2).reshape(size, 384, 16, 16)
            goal = F.normalize(F.interpolate(patches, size=(model.h5, model.h5), mode="bilinear", align_corners=False), dim=1)

            logits, neck = model.forward_with_l5(four_views(upright))
            upright_neck = neck.view(size, 4, 72, model.h5, model.h5)[:, 0]
            has_direction = (q.max(dim=1).values > 0.35).float()
            distance = 1.0 - (F.normalize(dino_proj(upright_neck), dim=1) * goal).sum(dim=1).mean(dim=(1, 2))
            loss = _equivariant_loss(logits.view(size, 4, 4), q) + 0.18 * (distance * has_direction).sum() / (has_direction.sum() + 1e-6)
            (loss / accum).backward()
            loss_sum += float(loss.detach())
            if step % accum == 0:
                torch.nn.utils.clip_grad_norm_([*model.parameters(), *dino_proj.parameters()], 2.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                ema.update(model, step=update)
            if step == 100 or step % 400 == 0:
                pace = (time.time() - started) / step
                left = (len(loader) - step + (args.segments - segment - 1) * len(loader)) * pace / 60
                print(
                    f"  segment {segment + 1}/{args.segments} step {step}/{len(loader)} loss {loss_sum / step:.4f}, {pace * 1000:.0f} ms/step, about {left:.0f} min left",
                    flush=True,
                )
        if not math.isfinite(loss_sum):
            raise RuntimeError("The loss is no longer a number; the last checkpoint is still good")

        logits_np = validation_logits(ema.module)
        wrong = wrong_at_coverage(logits_np, keep, coverage)
        history.append((segment + 1, loss_sum / max(1, len(loader)), wrong))
        is_best = wrong <= best_wrong
        best_wrong = min(best_wrong, wrong)
        result = f"{wrong:.2%} wrong turns" if math.isfinite(wrong) else "too unsure to compare"
        print(
            f"Segment {segment + 1}/{args.segments}: loss {loss_sum / max(1, len(loader)):.4f}, {result} at the shipped model's coverage "
            f"of {coverage:.1%} (shipped {shipped.wrong.mean():.2%}){part_notes(logits_np)}{' <- best' if is_best else ''}",
            flush=True,
        )
        state = {name: part.state_dict() for name, part in parts.items()}
        state |= {"segment": segment + 1, "best_wrong": best_wrong, "history": history}
        state["plan"] = (len(order), args.segments, batch, seed)
        torch.save(state, last.with_suffix(".tmp"))
        os.replace(last.with_suffix(".tmp"), last)
        if is_best:
            torch.save(ema.module.state_dict(), best.with_suffix(".tmp"))
            os.replace(best.with_suffix(".tmp"), best)

    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    logits_np = validation_logits(model)
    tau = calibrate(logits_np, keep, shipped)
    print(f"Temperature {tau:.3f}", flush=True)
    print(f"New model       {describe(rates(logits_np, keep, tau))}", flush=True)
    for name, mask in parts_of_val.items():
        print(f"  {name:<14}{describe(rates(logits_np, mask, tau))}", flush=True)
    print(f"Shipped model   {describe(shipped)}", flush=True)
    (run_dir / "history.json").write_text(json.dumps({"history": history, "tau": tau}))
    with torch.no_grad():
        final = model.mlp[-1]
        assert isinstance(final, nn.Linear)
        final.weight.div_(tau)
        final.bias.div_(tau)

    model_cpu = model.cpu().eval()
    _export_fp16_fused_onnx(model_cpu, args.out)
    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    sample = four_views(torch.from_numpy(val_views[0][None]))
    with torch.no_grad():
        drift = float(np.abs(model_cpu(sample).numpy() - sess.run(None, {"pixel_values": sample.numpy()})[0]).max())
    print(f"Exported {args.out} ({args.out.stat().st_size / (1 << 20):.2f} MB), largest difference from PyTorch {drift:.5f}", flush=True)
    if not drift <= 0.08:
        raise RuntimeError(f"The ONNX export drifted from PyTorch ({drift:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export NegPy's orientation model.")
    parser.add_argument("--work-dir", type=pathlib.Path, required=True, help="folder filled by prepare_orient_corpus.py")
    parser.add_argument("--run", default="v5", help="name for checkpoints; reuse it to carry on")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument(
        "--shipped", type=pathlib.Path, default=orient.orient_model_path(), help="model to beat (default: the one NegPy downloaded)"
    )
    parser.add_argument("--passes", type=float, default=3.0, help="times each photo is seen")
    parser.add_argument("--repeat-lying", type=int, default=3, help="times a photo of someone lying down is seen per pass")
    parser.add_argument(
        "--repeat-scripts", type=int, default=3, help="times a photo with text in another script than Latin is seen per pass"
    )
    parser.add_argument("--repeat-hard", type=int, default=3, help="times a photo the shipped model was not sure about is seen per pass")
    parser.add_argument("--fonts", type=pathlib.Path, help="fonts for generated lettering; without it none is generated")
    parser.add_argument("--start-from", help="finished run to train further, instead of starting from ImageNet weights")
    parser.add_argument("--lr-scale", type=float, default=1.0, help="multiplies every learning rate; use about 0.3 with --start-from")
    parser.add_argument("--segments", type=int, default=10, help="checkpoints and measurements per run")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="mps, cuda or cpu (default: the fastest available)")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many training photos (for a trial run)")
    train_and_export(parser.parse_args())


if __name__ == "__main__":
    main()
