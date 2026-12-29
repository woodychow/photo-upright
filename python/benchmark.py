"""Times auto_orient on this computer: `python python/benchmark.py`, or on its GPU with `python python/benchmark.py gpu`.
Opening the photo file is not counted."""

import os
import platform
import statistics
import sys
import time
from importlib.metadata import packages_distributions, version
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from photo_upright import MODELS, auto_orient, download_model

SIZES = [(1024, 683), (4000, 3000), (6000, 4000), (9504, 6336)]
RUNS = 30
SIDE_BY_SIDE = 4


def seconds(picture: Image.Image, model: str, device: str) -> float:
    start = time.perf_counter()
    auto_orient(picture, model=model, device=device)
    return time.perf_counter() - start


def main() -> None:
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    rng = np.random.default_rng(0)
    small = Image.fromarray(rng.integers(0, 256, (72, 108, 3), dtype=np.uint8))
    pictures = [small.resize(size, Image.Resampling.BICUBIC) for size in SIZES]

    runtime = packages_distributions()["onnxruntime"][0]  # onnxruntime-gpu, for example
    print(f"{platform.platform()}, {os.cpu_count()} cores, Python {platform.python_version()}, {runtime} {version(runtime)}")
    for model in MODELS:
        download_model(model)
        print(
            f"\nThe {model} model on the {device.upper()}\nFirst photo, with loading the model: {seconds(pictures[0], model, device) * 1000:.0f} ms"
        )
        for picture in pictures:
            times = [seconds(picture, model, device) * 1000 for _ in range(RUNS)]
            megapixels = picture.width * picture.height / 1e6
            print(
                f"{picture.width} x {picture.height} ({megapixels:.1f} MP): {statistics.median(times):.0f} ms, fastest {min(times):.0f} ms"
            )

        count = RUNS * SIDE_BY_SIDE
        with ThreadPoolExecutor(SIDE_BY_SIDE) as pool:
            start = time.perf_counter()
            list(pool.map(lambda _i: auto_orient(pictures[0], model=model, device=device), range(count)))
            rate = count / (time.perf_counter() - start)
        print(f"{SIDE_BY_SIDE} side by side, {SIZES[0][0]} x {SIZES[0][1]}: {rate:.0f} photos a second")


if __name__ == "__main__":
    main()
