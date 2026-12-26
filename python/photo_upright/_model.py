"""Where the model comes from, and the ONNX Runtime session it runs in. The package does not contain the model."""

from __future__ import annotations

import hashlib
import os
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np

# Names the cache folder, so a retired model's file never passes for the current one.
MODEL_VERSION = "v0.1.0-alpha"
MODEL_FILE = f"orient_{MODEL_VERSION}.onnx"
MODEL_URL = f"https://github.com/woodychow/photo-upright/releases/download/model-{MODEL_VERSION}/{MODEL_FILE}"
MODEL_BYTES = 10_271_058
MODEL_SHA256 = "2d355f2b9715cbfc15590621de2c72f871736b2e3fa4f249b7c180357b5abdba"

_CHUNK = 1 << 18
_TIMEOUT_S = 30
_REPLACE_TRIES = 20

_sessions: dict[str, Any] = {}
_sessions_lock = threading.Lock()


def default_model_path() -> Path:
    return Path.home() / ".cache" / "photo-upright" / MODEL_VERSION / MODEL_FILE


def download_model(path: Union[str, os.PathLike, None] = None, on_progress: Optional[Callable[[int, int], None]] = None) -> Path:
    """Fetches the model, unless it is there already. `on_progress(done, total)` reports bytes. The file appears
    at *path* only once it is complete and its checksum is right."""
    target = Path(path) if path is not None else default_model_path()
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.{uuid.uuid4().hex}.part")
    digest = hashlib.sha256()
    done = 0
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=_TIMEOUT_S) as response, open(part, "wb") as out:
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if on_progress is not None:
                    on_progress(done, MODEL_BYTES)
        if digest.hexdigest() != MODEL_SHA256:
            raise OSError(f"The download from {MODEL_URL} is damaged: its checksum is wrong")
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


def run_model(batch: np.ndarray, path: Union[str, os.PathLike, None] = None) -> np.ndarray:
    """`(N, 4)` logits for an `(N, 6, 288, 288)` batch. Safe to call from several threads."""
    return np.asarray(_session(path).run(None, {"pixel_values": batch})[0], dtype=np.float32)


def _session(path: Union[str, os.PathLike, None]) -> Any:
    key = os.fspath(path) if path is not None else str(default_model_path())
    with _sessions_lock:
        if key not in _sessions:
            if not os.path.isfile(key):
                raise FileNotFoundError(f"The model is not at {key}. Call photo_upright.download_model() first, or pass its path.")
            import onnxruntime as ort

            options = ort.SessionOptions()
            # Two threads a picture, so that an app can run several pictures side by side.
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            _sessions[key] = ort.InferenceSession(key, sess_options=options, providers=["CPUExecutionProvider"])
        return _sessions[key]
