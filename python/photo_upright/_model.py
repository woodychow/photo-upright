"""Where the models come from, and the ONNX Runtime sessions they run in. The package does not contain them."""

from __future__ import annotations

import hashlib
import os
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np

_RELEASES = "https://github.com/woodychow/photo-upright/releases/download"


@dataclass(frozen=True)
class Model:
    version: str  # names the cache folder, so a retired model's file never passes for the current one
    file: str
    bytes: int
    sha256: str
    # Divides the model's answers, and below 1 more photos pass the gates in `_predict.py`. This is the lowest value
    # that turned at most 0.5% of the validation photos the wrong way. A retrained model needs its own.
    temperature: float

    @property
    def url(self) -> str:
        return f"{_RELEASES}/model-{self.version}/{self.file}"


MODELS = {
    "lite": Model(
        version="v0.1.0-alpha",
        file="orient_v0.1.0-alpha.onnx",
        bytes=10_271_058,
        sha256="2d355f2b9715cbfc15590621de2c72f871736b2e3fa4f249b7c180357b5abdba",
        temperature=0.8684,
    ),
    "full": Model(
        version="full-v0.1.0-alpha",
        file="orient_full_v0.1.0-alpha.onnx",
        bytes=44_840_841,
        sha256="ea5af3f0ecf64d3747151689266b6c686a6a9994d80d7518a99a182bbb020d41",
        temperature=0.7260,
    ),
}

_CHUNK = 1 << 18
_TIMEOUT_S = 30
_REPLACE_TRIES = 20

_sessions: dict[str, Any] = {}
_sessions_lock = threading.Lock()


def find_model(name: str) -> Model:
    if name not in MODELS:
        raise ValueError(f"There is no model {name!r}, only {' and '.join(map(repr, MODELS))}")
    return MODELS[name]


def default_model_path(model: str = "lite") -> Path:
    found = find_model(model)
    return Path.home() / ".cache" / "photo-upright" / found.version / found.file


def download_model(
    model: str = "lite",
    *,
    path: Union[str, os.PathLike, None] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Fetches the "lite" or the "full" model, unless it is there already. `on_progress(done, total)` reports bytes.
    The file appears at *path* only once it is complete and its checksum is right."""
    wanted = find_model(model)
    target = Path(path) if path is not None else default_model_path(model)
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.{uuid.uuid4().hex}.part")
    digest = hashlib.sha256()
    done = 0
    try:
        with urllib.request.urlopen(wanted.url, timeout=_TIMEOUT_S) as response, open(part, "wb") as out:
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if on_progress is not None:
                    on_progress(done, wanted.bytes)
        if digest.hexdigest() != wanted.sha256:
            raise OSError(f"The download from {wanted.url} is damaged: its checksum is wrong")
        _put_in_place(part, target)
    finally:
        part.unlink(missing_ok=True)
    return target


def _put_in_place(part: Path, target: Path) -> None:
    """Windows refuses to replace a file while another download puts the same one there. That one is as good."""
    for tries_left in reversed(range(_REPLACE_TRIES)):
        try:
            os.replace(part, target)
            return
        except PermissionError:
            if target.is_file():
                return
            if not tries_left:
                raise
            time.sleep(0.05)


def run_model(batch: np.ndarray, model: str = "lite", path: Union[str, os.PathLike, None] = None) -> np.ndarray:
    """`(N, 4)` logits for an `(N, 6, 288, 288)` batch, at the model's temperature. Safe to call from several threads."""
    temperature = find_model(model).temperature
    session = _session(os.fspath(path) if path is not None else str(default_model_path(model)))
    return np.asarray(session.run(None, {"pixel_values": batch})[0], dtype=np.float32) / temperature


def _session(key: str) -> Any:
    with _sessions_lock:
        if key not in _sessions:
            if not os.path.isfile(key):
                raise FileNotFoundError(f"The model is not at {key}. Call photo_upright.download_model() for it first, or pass its path.")
            # Newer versions of ONNX Runtime send usage data to Microsoft unless this is set before they load.
            os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
            import onnxruntime as ort

            options = ort.SessionOptions()
            # Two threads a picture, so that an app can run several pictures side by side.
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            _sessions[key] = ort.InferenceSession(key, sess_options=options, providers=["CPUExecutionProvider"])
        return _sessions[key]
