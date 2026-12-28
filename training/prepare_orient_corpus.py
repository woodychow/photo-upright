"""Collect and pre-score the photos that `train_orient_model.py` trains on.

Every source allows reuse, and no photographer appears in two splits:
    - Open Images train split (CC BY 2.0): the bulk of the corpus, plus the photos TextOCR
      picked for their signs and printed text.
    - Open Images validation split (CC BY 2.0): used to choose and calibrate the model.
    - More Open Images photos of people lying down, asleep, crawling or doing yoga (CC BY 2.0),
      because a model that has seen few of them turns the head up instead of the photo.
    - CORD v2 receipts (CC BY 4.0) and Poly Haven textures (CC0).

Open Images records how far each photo has to be turned to stand upright. That label is used
instead of keeping only the photos a teacher model already gets right, so hard photos stay in.
Photos are stored upright, at most 640 px, in one `images.bin` with an `index.tsv` that also
holds the teacher's probabilities. Stop and rerun at any time: finished photos are skipped.

Usage, from a NegPy checkout:
    uv run --with pyarrow python <this folder>/prepare_orient_corpus.py --work-dir <folder> \\
        --holdout-ids <file with one Open Images id per line>

Add `--only-lying` to put the photos of people lying down in a folder that already has the rest.
`--add-list` adds photos picked some other way, such as the ones with lettering in many scripts.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import csv
import http.client
import io
import json
import math
import os
import pathlib
import random
import threading
import time
from typing import Iterator, NamedTuple, Optional
import urllib.request

import numpy as np
from PIL import Image

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # ONNX Runtime sends usage data to Microsoft otherwise

META_URL = "https://storage.googleapis.com/openimages/2018_04/{0}"
META = {
    "train": "train/train-images-boxable-with-rotation.csv",
    "validation": "validation/validation-images-with-rotation.csv",
    "test": "test/test-images-with-rotation.csv",
}
LAY_URL = "https://storage.googleapis.com/openimages/v6/oidv6-{0}-annotations-vrd.csv"
LABELS_URL = "https://storage.googleapis.com/openimages/v7/oidv7-{0}-annotations-human-imagelabels.csv"
TEXTOCR_URL = "https://dl.fbaipublicfiles.com/textvqa/data/textocr/TextOCR_0.1_val.json"
CORD_URL = "https://huggingface.co/api/datasets/naver-clova-ix/cord-v2/parquet/default/test/0.parquet"
TEACHER_URL = "https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection/resolve/main/orientation_model_v2_0.9882.onnx"
IMAGE_HOST = "open-images-dataset.s3.amazonaws.com"
TEXTURE_LIST_URL = "https://api.polyhaven.com/assets?type=textures"
TEXTURE_URL = "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{0}/{0}_diff_1k.jpg"
USER_AGENT = {"User-Agent": "orientation-model-training/0.1"}

LAY = "/m/051_dmw"  # marks a person who is lying down
LYING_LABELS = {
    *("/m/06xzh", "/m/05c1ypb", "/m/027s69l", "/m/061hd_", "/m/01q8_b"),  # sleep, nap, bedtime, infant bed, hammock
    *("/m/0gm8670", "/m/080cpdy", "/m/02gy5l", "/m/087zy", "/m/0b_nd"),  # planking, plank, pilates, yoga, massage
    *("/m/0fq1l67", "/m/02rx0db", "/m/02n6m5", "/m/0h8n5np"),  # crawling, tummy time, sun tanning, sleep mask
}
STORE_EDGE = 640
TEACHER_SIZE = 384
TURNS = {"0.0": 0, "90.0": 1, "180.0": 2, "270.0": 3}  # degrees counter-clockwise -> quarter turns
# Walls, roofs, planks and bark do show which way is up.
TEXTURE_KEEP = {"aerial", "terrain", "floor", "fabric", "rock", "sand", "concrete", "asphalt", "leather", "snow"}
TEXTURE_SKIP = {"wall", "roofing", "brick", "bark", "wood", "plaster-concrete", "facade"}

_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


class Photo(NamedTuple):
    key: str
    split: str
    source: str
    turns: int
    url: str
    author: str
    title: str
    page: str


class Prepared(NamedTuple):
    photo: Photo
    jpeg: bytes
    size: tuple[int, int]
    teacher_input: np.ndarray


def _fetch(url: str, dest: pathlib.Path) -> pathlib.Path:
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        print(f"Downloading {url}", flush=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=120) as resp, open(part, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        os.replace(part, dest)
    return dest


def _fetch_lines(url: str, dest: pathlib.Path, needles: set[str]) -> list[list[str]]:
    """The rows of a big CSV with one of `needles` in them. Only those rows are kept on disk."""
    if not dest.is_file():
        print(f"Filtering {url}", flush=True)
        wanted = [n.encode() + b"," for n in needles]
        part = dest.with_suffix(".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=120) as resp, open(part, "wb") as out:
            out.writelines(line for line in resp if any(w in line for w in wanted))
        os.replace(part, dest)
    return [line.split(",") for line in dest.read_text(encoding="utf-8").splitlines()]


def _rows(path: pathlib.Path) -> Iterator[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _open_images(row: dict[str, str], split: str, source: str, folder: Optional[str] = None) -> Photo:
    url = f"/{folder or ('train' if split == 'train' else 'validation')}/{row['ImageID']}.jpg"
    return Photo(row["ImageID"], split, source, TURNS[row["Rotation"]], url, row["Author"], row["Title"], row["OriginalLandingURL"])


def select_photos(work_dir: pathlib.Path, holdout_ids: set[str], n_train: int, n_val: int, seed: int) -> list[Photo]:
    lists = work_dir / "lists"
    meta = {k: _fetch(META_URL.format(v), lists / pathlib.Path(v).name) for k, v in META.items()}
    text_ids = set(json.loads(_fetch(TEXTOCR_URL, lists / "TextOCR_0.1_val.json").read_text())["imgs"])

    held_out = {r["AuthorProfileURL"] for split in ("test", "train") for r in _rows(meta[split]) if r["ImageID"] in holdout_ids}
    if holdout_ids and not held_out:
        raise SystemExit("None of the holdout ids are in Open Images")

    def pick(split: str, blocked: set[str], limit: int, per_author: int) -> tuple[list[Photo], set[str]]:
        rows = [r for r in _rows(meta[split]) if r["Rotation"] in TURNS and r["AuthorProfileURL"] not in blocked]
        random.Random(seed).shuffle(rows)
        if split == "train":  # photos with readable text first; the rest stays a random sample
            rows.sort(key=lambda r: r["ImageID"] not in text_ids)
        used: Counter[str] = Counter()
        out: list[Photo] = []
        for r in rows:
            is_text = split == "train" and r["ImageID"] in text_ids
            if len(out) >= limit:
                break
            if used[r["AuthorProfileURL"]] >= per_author and not is_text:
                continue
            used[r["AuthorProfileURL"]] += 1
            out.append(_open_images(r, "train" if split == "train" else "val", "text" if is_text else "photo"))
        return out, set(used)

    val, val_authors = pick("validation", held_out, n_val, 1)
    train, _ = pick("train", held_out | val_authors, n_train, 2)
    # Shuffle so an interrupted download is still a fair sample of the whole corpus.
    random.Random(seed + 1).shuffle(train)
    return val + train


def select_lying(work_dir: pathlib.Path, stored: dict[str, str], holdout_ids: set[str], n_val: int, seed: int) -> list[Photo]:
    """More photos of people lying down, on top of `stored` (photo id to split), with the splits still sharing no photographer."""
    lists = work_dir / "lists"
    candidates: dict[str, list[dict[str, str]]] = {}
    authors: dict[str, set[str]] = {"train": set(), "val": set(), "held": set()}
    for split, short in (("train", "train"), ("validation", "val"), ("test", "test")):
        lying: set[str] = set()
        if split != "test":
            lying |= {r[0] for r in _fetch_lines(LAY_URL.format(split), lists / f"lying_{split}_people.csv", {LAY})}
            labels = _fetch_lines(LABELS_URL.format(short), lists / f"lying_{split}_labels.csv", LYING_LABELS)
            lying |= {r[0] for r in labels if float(r[3] or 0) == 1.0}  # 0 means someone checked and it is not there
        candidates[split] = []
        for r in _rows(_fetch(META_URL.format(META[split]), lists / pathlib.Path(META[split]).name)):
            photo_id = r["ImageID"]
            if photo_id in holdout_ids:
                authors["held"].add(r["AuthorProfileURL"])
            elif photo_id in stored:
                authors[stored[photo_id]].add(r["AuthorProfileURL"])
            elif photo_id in lying and r["Rotation"] in TURNS:
                candidates[split].append(r)
        random.Random(seed).shuffle(candidates[split])

    def pick(split: str, limit: float, per_author: int, folders: tuple[str, ...], allowed) -> list[Photo]:
        used: Counter[str] = Counter()
        out: list[Photo] = []
        for folder in folders:
            for r in candidates[folder]:
                author = r["AuthorProfileURL"]
                if len(out) < limit and used[author] < per_author and allowed(author):
                    used[author] += 1
                    out.append(_open_images(r, split, "lying", folder))
        authors[split] |= set(used)
        return out

    val = pick("val", n_val, 2, ("validation", "train"), lambda a: a not in authors["train"] and a not in authors["held"])
    train = pick("train", math.inf, 6, ("train",), lambda a: a not in authors["val"] and a not in authors["held"])
    return val + train


def select_listed(work_dir: pathlib.Path, path: pathlib.Path) -> list[Photo]:
    """The photos named in a tab-separated file: Open Images id, folder it comes from, split and source.

    Whoever writes the list sees to it that no photographer ends up in two splits.
    """
    wanted = {r[0]: r[1:4] for r in (line.split("\t") for line in path.read_text(encoding="utf-8").splitlines())}
    out = []
    for folder in sorted({w[0] for w in wanted.values()}):
        for r in _rows(_fetch(META_URL.format(META[folder]), work_dir / "lists" / pathlib.Path(META[folder]).name)):
            w = wanted.get(r["ImageID"])
            if w and w[0] == folder and r["Rotation"] in TURNS:
                out.append(_open_images(r, w[1], w[2], folder))
    random.Random(0).shuffle(out)
    return out


def select_textures(work_dir: pathlib.Path) -> list[Photo]:
    listing = json.loads(_fetch(TEXTURE_LIST_URL, work_dir / "lists" / "polyhaven.json").read_text())
    out = []
    for name, info in sorted(listing.items()):
        cats = {c.lower() for c in info.get("categories", [])}
        if cats & TEXTURE_KEEP and not cats & TEXTURE_SKIP:
            page = f"https://polyhaven.com/a/{name}"
            out.append(Photo(name, "train", "texture", 0, TEXTURE_URL.format(name), ", ".join(info.get("authors", {})), info["name"], page))
    return out


def cord_receipts(work_dir: pathlib.Path, limit: int) -> Iterator[tuple[Photo, bytes]]:
    import pyarrow.parquet as pq

    table = pq.read_table(_fetch(CORD_URL, work_dir / "lists" / "cord_0.parquet"), columns=["image"])
    for i, cell in enumerate(table["image"].to_pylist()[:limit]):
        yield Photo(f"cord_{i:05d}", "train", "receipt", 0, "", "CORD v2", "", "https://github.com/clovaai/cord"), cell["bytes"]


_local = threading.local()


def _get(url: str) -> Optional[bytes]:
    """Fetch one file. Open Images paths reuse the thread's connection, which is several times faster."""
    for attempt in range(4):
        try:
            if url.startswith("https://"):
                with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=60) as resp:
                    return resp.read()
            conn = getattr(_local, "conn", None)
            if conn is None:
                conn = _local.conn = http.client.HTTPSConnection(IMAGE_HOST, timeout=30)
            conn.request("GET", url)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                return body
            if resp.status in (403, 404):
                return None
        except Exception:
            _local.conn = None
        time.sleep(0.5 * 2**attempt)
    return None


def prepare(photo: Photo, raw: Optional[bytes] = None) -> Optional[Prepared]:
    raw = raw if raw is not None else _get(photo.url)
    if raw is None:
        return None
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None
    if min(im.size) < 160:
        return None
    if photo.turns:
        im = im.transpose({1: Image.Transpose.ROTATE_90, 2: Image.Transpose.ROTATE_180, 3: Image.Transpose.ROTATE_270}[photo.turns])
    if max(im.size) > STORE_EDGE:
        im.thumbnail((STORE_EDGE, STORE_EDGE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    square = im.resize((TEACHER_SIZE + 24, TEACHER_SIZE + 24), Image.Resampling.BILINEAR).crop(
        (12, 12, 12 + TEACHER_SIZE, 12 + TEACHER_SIZE)
    )
    x = (np.asarray(square, dtype=np.float32) / 255.0 - _MEAN) / _STD
    return Prepared(photo, buf.getvalue(), im.size, x)


class Teacher:
    """The orientation teacher, with its classes put in NegPy's counter-clockwise order."""

    def __init__(self, path: pathlib.Path) -> None:
        import onnxruntime as ort

        coreml = ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"})
        providers = [coreml] if "CoreMLExecutionProvider" in ort.get_available_providers() else []
        self._session = ort.InferenceSession(str(path), providers=[*providers, "CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self._perm = [0, 1, 2, 3]

    def _logits(self, x: np.ndarray) -> np.ndarray:
        batch = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        return np.asarray(self._session.run(None, {self._input: batch})[0], dtype=np.float64)[0]

    def calibrate(self, upright: list[Prepared]) -> None:
        votes = np.zeros((4, 4), dtype=np.int64)
        for item in upright:
            for u in range(4):
                votes[u, int(self._logits(np.rot90(item.teacher_input, k=-u)).argmax())] += 1
        self._perm = [int(v.argmax()) for v in votes]
        if len(set(self._perm)) != 4:
            raise RuntimeError(f"Could not match the teacher's classes: {votes.tolist()}")
        print(f"Teacher class order {self._perm}, votes {votes.tolist()}", flush=True)

    def __call__(self, item: Prepared) -> tuple[Prepared, np.ndarray]:
        z = self._logits(item.teacher_input)
        p = np.exp(z - z.max())
        return item, (p / p.sum())[self._perm]


class Store:
    """Append-only photo pack: `images.bin` plus one `index.tsv` line per finished photo."""

    def __init__(self, work_dir: pathlib.Path) -> None:
        self.bin_path, self.index_path = work_dir / "images.bin", work_dir / "index.tsv"
        self.done: set[str] = set()
        end = 0
        if self.index_path.is_file():
            good = []
            for line in self.index_path.read_text(encoding="utf-8").splitlines():
                parts = line.split("\t")
                if len(parts) == 11:
                    good.append(line)
                    self.done.add(parts[0])
                    end = max(end, int(parts[3]) + int(parts[4]))
            self.index_path.write_text("".join(g + "\n" for g in good), encoding="utf-8")
        self.bin_path.touch()
        os.truncate(self.bin_path, end)
        self._bin = open(self.bin_path, "ab")
        self._index = open(self.index_path, "a", encoding="utf-8")
        self._offset = end

    def add(self, item: Prepared, q: np.ndarray) -> None:
        self._bin.write(item.jpeg)
        fields = [item.photo.key, item.photo.split, item.photo.source, self._offset, len(item.jpeg), *item.size, *(f"{v:.5f}" for v in q)]
        self._offset += len(item.jpeg)
        self._index.write("\t".join(map(str, fields)) + "\n")
        self.done.add(item.photo.key)
        if len(self.done) % 500 == 0:
            self.flush()

    def flush(self) -> None:
        self._bin.flush()
        self._index.flush()


def run(work_dir: pathlib.Path, photos: list[Photo], receipts: int, connections: int) -> None:
    store = Store(work_dir)
    teacher = Teacher(_fetch(TEACHER_URL, work_dir / "lists" / "teacher_orientation.onnx"))
    probe = ([p for p in photos if p.split == "val"] or photos)[:40]
    with ThreadPoolExecutor(16) as pool:
        teacher.calibrate([x for x in pool.map(prepare, probe) if x is not None])

    # Receipts first: they come from one local file.
    for photo, raw in cord_receipts(work_dir, receipts):
        if photo.key not in store.done and (item := prepare(photo, raw)) is not None:
            store.add(*teacher(item))

    todo = [p for p in photos if p.key not in store.done]
    print(f"{len(store.done)} already stored, {len(todo)} to fetch", flush=True)
    started, failed, finished = time.time(), 0, 0
    with ThreadPoolExecutor(connections) as net, ThreadPoolExecutor(3) as score:
        queue = iter(todo)
        loading: set[Future] = set()
        scoring: set[Future] = set()
        exhausted = False
        while not exhausted or loading or scoring:
            while not exhausted and len(loading) + len(scoring) < 4 * connections:
                photo = next(queue, None)
                if photo is None:
                    exhausted = True
                else:
                    loading.add(net.submit(prepare, photo))
            finished_now, _ = wait(loading | scoring, return_when=FIRST_COMPLETED)
            for fut in finished_now:
                if fut in loading:
                    loading.discard(fut)
                    item = fut.result()
                    if item is None:
                        failed += 1
                    else:
                        scoring.add(score.submit(teacher, item))
                else:
                    scoring.discard(fut)
                    store.add(*fut.result())
                    finished += 1
                    if finished % 5000 == 0:
                        rate = finished / (time.time() - started)
                        print(f"  {finished}/{len(todo)} at {rate:.0f}/s, {(len(todo) - finished) / rate / 60:.0f} min left", flush=True)
    store.flush()
    print(f"Stored {len(store.done)} photos, {failed} could not be fetched", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect the photos for NegPy's orientation model.")
    parser.add_argument("--work-dir", type=pathlib.Path, required=True)
    parser.add_argument("--holdout-ids", type=pathlib.Path, help="Open Images ids whose photographers must not be used")
    parser.add_argument("--train", type=int, default=94_000)
    parser.add_argument("--val", type=int, default=2_500)
    parser.add_argument("--lying-val", type=int, default=420, help="validation photos of people lying down")
    parser.add_argument("--only-lying", action="store_true", help="only add photos of people lying down to a filled folder")
    parser.add_argument(
        "--add-list", type=pathlib.Path, help="only add the photos in this file (id, folder, split, source) to a filled folder"
    )
    parser.add_argument("--receipts", type=int, default=100)
    parser.add_argument("--connections", type=int, default=48)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()

    holdout = set(args.holdout_ids.read_text().split()) if args.holdout_ids else set()
    if args.add_list:
        photos = select_listed(args.work_dir, args.add_list)
    elif args.only_lying:
        index = [line.split("\t") for line in (args.work_dir / "index.tsv").read_text(encoding="utf-8").splitlines()]
        stored = {r[0]: r[1] for r in index if r[2] != "lying"}
        photos = select_lying(args.work_dir, stored, holdout, args.lying_val, args.seed)
    else:
        photos = select_photos(args.work_dir, holdout, args.train, args.val, args.seed)
        photos += select_lying(args.work_dir, {p.key: p.split for p in photos}, holdout, args.lying_val, args.seed)
        photos += select_textures(args.work_dir)
    print(f"Selected {dict(Counter((p.split, p.source) for p in photos))}, turned photos {sum(p.turns > 0 for p in photos)}", flush=True)
    # Photos added later get their own file, so the first list of credits stays as it is.
    credits = f"credits_{args.add_list.stem}.csv" if args.add_list else "credits_lying.csv" if args.only_lying else "credits.csv"
    with open(args.work_dir / credits, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["id", "split", "author", "title", "page", "licence"])
        out.writerows([p.key, p.split, p.author, p.title, p.page, "CC0" if p.source == "texture" else "CC BY 2.0"] for p in photos)
    run(args.work_dir, photos, args.receipts, args.connections)


if __name__ == "__main__":
    main()
