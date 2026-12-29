"""Where the models come from, and the ONNX Runtime sessions they run in. The package does not contain them."""

from __future__ import annotations

import hashlib
import os
import shutil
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
        version="full-v0.1.1-alpha",
        file="orient_full_v0.1.1-alpha.onnx",
        bytes=44_864_854,
        sha256="694b1635744e5a238f1ab30d1bb4efed2ea247358dc8a915933fed41cf9fabed",
        temperature=0.7260,
    ),
}

DEVICES = ("cpu", "gpu")

_CHUNK = 1 << 18
_TIMEOUT_S = 30
_REPLACE_TRIES = 20
_CONVERTED_DAYS = 30
_CONVERT_BYTES = 500_000_000
_CONVERT_WAIT_S = 60.0

_sessions: dict[tuple[str, str], Any] = {}
_sessions_locks = {device: threading.Lock() for device in DEVICES}  # no picture on the CPU waits for the GPU


def find_model(name: str) -> Model:
    if name not in MODELS:
        raise ValueError(f"There is no model {name!r}, only {' and '.join(map(repr, MODELS))}")
    return MODELS[name]


def check_device(name: str) -> None:
    if name not in DEVICES:
        raise ValueError(f"There is no device {name!r}, only {' and '.join(map(repr, DEVICES))}")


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


def run_model(batch: np.ndarray, model: str = "lite", path: Union[str, os.PathLike, None] = None, device: str = "cpu") -> np.ndarray:
    """`(4, 4)` logits for a `(4, 6, 288, 288)` batch, at the model's temperature. Safe to call from several threads."""
    temperature = find_model(model).temperature
    session = _session(os.fspath(path) if path is not None else str(default_model_path(model)), device)
    return np.asarray(session.run(None, {"pixel_values": batch})[0], dtype=np.float32) / temperature


def _session(path: str, device: str = "cpu") -> Any:
    key = (path, device)
    with _sessions_locks[device]:
        if key not in _sessions:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"The model is not at {path}. Call photo_upright.download_model() for it first, or pass its path.")
            # Newer versions of ONNX Runtime send usage data to Microsoft unless this is set before they load.
            os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
            import onnxruntime as ort

            options = ort.SessionOptions()
            # Two threads a picture, so that an app can run several pictures side by side.
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            if device == "gpu":
                _sessions[key] = _gpu_session(ort, path, options)
            else:
                _sessions[key] = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
        return _sessions[key]


def _gpu_session(ort: Any, path: str, options: Any) -> Any:
    """A session on a Mac's GPU, through Core ML. Core ML converts the model, and macOS caches the result by its folder.
    So each model has one fixed folder. In a new one, each start of an app would add another 86 MB for the full model."""
    # Older versions ignore the settings below without a word.
    if "CoreMLExecutionProvider" not in ort.get_available_providers() or tuple(map(int, ort.__version__.split(".")[:2])) < (1, 21):
        raise RuntimeError("device='gpu' needs a Mac and ONNX Runtime 1.21 or newer. Use device='cpu'.")
    import fcntl

    # Core ML refuses a model that takes any number of views.
    options.add_free_dimension_override_by_name("batch", 4)
    options.log_severity_level = 3  # errors only: it warns at each start that a few steps stay on the CPU
    try:
        cache = Path.home() / ".cache" / "photo-upright" / "coreml"
        cache.mkdir(parents=True, exist_ok=True)
        # Core ML ends the whole process when the disk is full.
        if shutil.disk_usage(cache).free < _CONVERT_BYTES:
            raise OSError(f"less than {_CONVERT_BYTES // 1_000_000} MB are free on the disk")
        # Named by what is in the file, since an app may unpack it to a new place at each start. ONNX Runtime uses the
        # path in its own names, so it gets the bytes.
        model = Path(path).read_bytes()
        folder = cache / f"{hashlib.sha256(model).hexdigest()[:24]}-{ort.__version__}"
        folder.mkdir(exist_ok=True)
        with open(folder / "lock", "w") as lock:
            _wait_for(lock)
            try:
                _remove_unused(cache)
                return _converted_session(ort, model, options, folder)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)  # closing is not enough if the process has forked meanwhile
    except Exception as error:
        raise RuntimeError(f"Core ML cannot run the model at {path}: {error}. Use device='cpu'.") from error


def _converted_session(ort: Any, model: bytes, options: Any, folder: Path) -> Any:
    """A session with the converted model in *folder*, made first if it is missing, incomplete or damaged."""
    converted, finished = folder / "model", folder / "finished"
    settings = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU", "ModelCacheDirectory": str(converted)}
    while True:
        kept = finished.is_file()
        if not kept:
            shutil.rmtree(converted, ignore_errors=True)
            converted.mkdir(parents=True)
        try:
            session = ort.InferenceSession(
                model, sess_options=options, providers=[("CoreMLExecutionProvider", settings), "CPUExecutionProvider"]
            )
            finished.touch()
            return session
        except Exception:
            finished.unlink(missing_ok=True)
            if not kept:
                shutil.rmtree(converted, ignore_errors=True)
                raise


def _wait_for(lock: Any) -> None:
    """Takes the lock on an open file. One process converts a model, and the others wait for it, but not for ever."""
    import fcntl

    end = time.monotonic() + _CONVERT_WAIT_S
    while True:
        try:
            return fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if time.monotonic() > end:
                raise TimeoutError("another process has been preparing it for too long") from None
            time.sleep(0.05)


def _remove_unused(cache: Path) -> None:
    """Removes the converted models that nothing has used for a while. One in use is locked, or its lock file is new."""
    import fcntl

    for file in cache.glob("*/lock"):
        try:
            with open(file) as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if time.time() - os.fstat(lock.fileno()).st_mtime > _CONVERTED_DAYS * 86400:
                    shutil.rmtree(file.parent, ignore_errors=True)
        except OSError:
            continue
