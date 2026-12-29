"""The package without its model, and with it when the file is there."""

import dataclasses
import hashlib
import io
import os
import pathlib
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from photo_upright import (
    MODELS,
    OrientPrediction,
    _model,
    _predict,
    auto_orient,
    default_model_path,
    download_model,
    smooth_roll,
)
from photo_upright._predict import IMAGE_SIZE, model_input, pool_views


def _sky_ground_positive(h: int = 160, w: int = 240) -> np.ndarray:
    """Synthetic positive image whose top half is bright blue sky and bottom half is dark textured ground."""
    rng = np.random.default_rng(7)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[: h // 2] = (170, 205, 245)
    img[h // 2 :] = (45, 70, 35)
    noise = rng.integers(-12, 13, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _mock_gravity_runner(batch: np.ndarray) -> np.ndarray:
    """Deterministic 4-class oracle on foveated `(6, 224, 224)` views: locates the active
    non-zero letterbox region in periphery channels `0..2` and scores which side is brightest:
    bright top -> class 0 (upright), bright right -> class 1 (needs 1 CCW turn),
    bright bottom -> class 2 (needs 2 CCW turns), bright left -> class 3 (needs 3 CCW turns)."""
    logits = np.zeros((batch.shape[0], 4), dtype=np.float32)
    for i, view in enumerate(batch):
        periph = view[:3]
        mask = np.any(np.abs(periph) > 1e-5, axis=0)
        ys = np.where(mask.any(axis=1))[0]
        xs = np.where(mask.any(axis=0))[0]
        sub = periph[:, ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1] if (len(ys) and len(xs)) else periph
        lum = sub.mean(axis=0)
        h, w = lum.shape
        scores = np.array(
            [
                lum[: max(1, h // 3), :].mean(),  # top bright -> upright (0 turns needed)
                lum[:, w - max(1, w // 3) :].mean(),  # right bright -> rotated 90 CW, needs 1 CCW turn
                lum[h - max(1, h // 3) :, :].mean(),  # bottom bright -> upside down, needs 2 CCW turns
                lum[:, : max(1, w // 3)].mean(),  # left bright -> rotated 90 CCW, needs 3 CCW turns
            ],
            dtype=np.float32,
        )
        logits[i] = scores * 6.0
    return logits


@pytest.mark.parametrize("true_turns", [0, 1, 2, 3])
@pytest.mark.parametrize("size", [(160, 240), (120, 320)])
def test_the_answer_is_equivariant_across_rotations_and_panoramas(true_turns: int, size: tuple[int, int]) -> None:
    upright = _sky_ground_positive(*size)
    rotated = np.rot90(upright, k=-true_turns) if true_turns else upright
    pred = auto_orient(rotated, run_logits=_mock_gravity_runner)
    assert pred.turns_ccw == true_turns
    assert pred.confidence >= 0.80
    assert pred.margin >= 0.50


def test_it_abstains_on_uniform_and_ambiguous_inputs() -> None:
    flat = np.full((128, 128, 3), 120, dtype=np.uint8)
    called = False

    def runner(_b: np.ndarray) -> np.ndarray:
        nonlocal called
        called = True
        return np.zeros((4, 4), dtype=np.float32)

    blank = auto_orient(flat, run_logits=runner)
    assert blank.turns_ccw == 0 and blank.unsure
    assert not called  # short-circuited before ONNX inference

    # Non-uniform input whose logits have near-tied top-2 classes abstains via the margin gate.
    textured = _sky_ground_positive()
    ambiguous = lambda b: np.tile(np.array([[2.0, 1.9, 0.0, 0.0]], dtype=np.float32), (b.shape[0], 1))  # noqa: E731
    doubtful = auto_orient(textured, run_logits=ambiguous)
    assert doubtful.turns_ccw == 0 and doubtful.unsure

    confident = auto_orient(textured, run_logits=_mock_gravity_runner)
    assert confident.turns_ccw == 0 and not confident.unsure


def test_letterbox_preserves_extreme_top_and_bottom_bands_on_portrait_frames() -> None:
    # Sky only in top 12% and dark ground only in bottom 12% of a 2:3 portrait frame; center 76% is uniform gray.
    # Center-cropping to 1:1 would erase both bands; aspect-preserving 6-channel foveated canvas keeps both in ch 0..2.
    img = np.full((300, 200, 3), 128, dtype=np.uint8)
    img[:36] = (235, 245, 255)
    img[-36:] = (15, 20, 15)
    prepared = model_input(img)
    assert prepared is not None
    canvas, std = prepared
    assert canvas.shape == (IMAGE_SIZE, IMAGE_SIZE, 6) and std > 0.05
    pred = auto_orient(img, run_logits=_mock_gravity_runner)
    assert pred.turns_ccw == 0 and pred.confidence >= 0.70 and pred.disagreement < 0.05


def test_view_disagreement_gate_abstains_when_views_contradict() -> None:
    # Two views scream u=0 (`r=0->j=0`, `r=2->j=2`) with huge logits while two scream u=2 (`r=1->j=1`, `r=3->j=3`),
    # nudged slightly toward u=1/0 so naive argmax would pick a winner, but high JSD disagreement forces abstention.
    contradictory = lambda _b: np.array(  # noqa: E731
        [
            [8.0, 2.0, -5.0, -5.0],  # r=0 votes u=0
            [-5.0, 8.0, -5.0, 1.0],  # r=1 (`j=1 -> u=2`) votes u=2
            [-4.0, -5.0, 8.0, 1.5],  # r=2 (`j=2 -> u=0`) votes u=0
            [-5.0, 1.0, -5.0, 7.5],  # r=3 (`j=3 -> u=2`) votes u=2
        ],
        dtype=np.float32,
    )
    pred = auto_orient(_sky_ground_positive(), run_logits=contradictory)
    assert pred.disagreement > 0.36
    assert pred.turns_ccw == 0


def test_log_pool_suppresses_single_hallucinating_view() -> None:
    # Views r=0,1,2 agree strongly on u=1, while view r=3 hallucinates u=3 (`j = (3 - 3) % 4 = 0`).
    logits = np.array(
        [
            [0.0, 4.0, 0.0, 0.0],  # r=0 -> j=1 -> u=1
            [4.0, 0.0, 0.0, 0.0],  # r=1 -> j=0 -> u=1
            [0.0, 0.0, 0.0, 4.0],  # r=2 -> j=3 -> u=1
            [5.0, -3.0, 0.0, 0.0],  # r=3 -> j=0 -> u=3 (outlier view; penalized in log space at j=1 -> u=0, j=2 -> u=1)
        ],
        dtype=np.float32,
    )
    probs = pool_views(logits)[0]
    assert int(probs.argmax()) == 1 and float(probs[1]) > 0.80


def test_smooth_roll_rescues_borderline_strip_frame_without_clobbering_portrait() -> None:
    # Five confident upside-down frames (`u=2` on base_rot=0, plus one already rotated `base_rot=2, u=0`),
    # one borderline upside-down frame (`p[2]=0.56`, below 0.60 gate), and one clear portrait shot (`u=1, p[1]=0.86`).
    confident_ud = OrientPrediction(2, 0.88, 0.82, (0.04, 0.04, 0.88, 0.04), 0.01)
    already_fixed = OrientPrediction(0, 0.87, 0.81, (0.87, 0.05, 0.04, 0.04), 0.01)
    borderline_ud = OrientPrediction(0, 0.56, 0.34, (0.22, 0.11, 0.56, 0.11), 0.02)
    lone_portrait = OrientPrediction(1, 0.86, 0.79, (0.04, 0.86, 0.07, 0.03), 0.01)
    blank_leader = OrientPrediction(0, 0.25, 0.0, (0.25, 0.25, 0.25, 0.25), 0.0)

    preds = [confident_ud, confident_ud, confident_ud, confident_ud, already_fixed, borderline_ud, lone_portrait, blank_leader]
    base_rots = [0, 0, 0, 0, 2, 0, 0, 0]
    pooled = smooth_roll(preds, rotations=base_rots)

    assert pooled[5].turns_ccw == 2 and pooled[5].confidence >= 0.60  # rescued!
    assert pooled[6].turns_ccw == 1  # lone portrait preserved!
    assert pooled[7].turns_ccw == 0 and pooled[7].margin == 0.0  # blank leader stays abstained!


def test_sticky_hmm_handles_mixed_upright_and_upside_down_strips_on_one_roll() -> None:
    # Strip 1-2 (frames 0..11) scanned right-way-up (`u=0`), Strip 3 (frames 12..17) inserted upside-down (`u=2`)
    # with frame 15 borderline (`p[2]=0.55`). Bag-of-frames would lean toward `u=0` (12 vs 5); Sticky-HMM locks Strip 3 to `u=2`.
    up_ok = OrientPrediction(0, 0.90, 0.85, (0.90, 0.04, 0.02, 0.04), 0.01)
    ud_ok = OrientPrediction(2, 0.90, 0.85, (0.02, 0.04, 0.90, 0.04), 0.01)
    ud_borderline = OrientPrediction(0, 0.55, 0.30, (0.25, 0.10, 0.55, 0.10), 0.02)

    roll = [up_ok] * 12 + [ud_ok, ud_ok, ud_ok, ud_borderline, ud_ok, ud_ok]
    pooled = smooth_roll(roll)
    assert all(p.turns_ccw == 0 for p in pooled[:12])
    assert pooled[15].turns_ccw == 2 and pooled[15].confidence >= 0.60


def test_a_pillow_image_and_its_pixels_get_the_same_answer() -> None:
    pixels = np.rot90(_sky_ground_positive(), k=-1).copy()
    expected = auto_orient(pixels, run_logits=_mock_gravity_runner)
    assert expected.turns_ccw == 1
    assert auto_orient(Image.fromarray(pixels), run_logits=_mock_gravity_runner) == expected
    gray = Image.fromarray(pixels).convert("L")
    assert auto_orient(gray, run_logits=_mock_gravity_runner).turns_ccw == 1


@pytest.mark.parametrize("wrong", [np.zeros((9, 9, 3), np.float32), np.zeros((9, 9), np.uint8), np.zeros((9, 9, 4), np.uint8)])
def test_other_arrays_are_refused(wrong: np.ndarray) -> None:
    with pytest.raises(ValueError, match="uint8"):
        auto_orient(wrong, run_logits=_mock_gravity_runner)


def test_a_tiny_picture_is_unsure() -> None:
    assert auto_orient(np.zeros((7, 90, 3), np.uint8), run_logits=_mock_gravity_runner).unsure


def test_smooth_roll_compares_only_frames_with_the_same_mirrors() -> None:
    sure = OrientPrediction(2, 0.90, 0.85, (0.02, 0.04, 0.90, 0.04), 0.01)
    nearly = OrientPrediction(0, 0.55, 0.30, (0.25, 0.10, 0.55, 0.10), 0.02, unsure=True)
    roll = [sure] * 5 + [nearly]
    assert smooth_roll(roll)[5].turns_ccw == 2
    assert smooth_roll(roll, mirrors=[(False, False)] * 5 + [(True, False)])[5].unsure
    assert smooth_roll(roll[3:]) == roll[3:]  # too few to compare


def test_smooth_roll_takes_any_iterable_and_one_turn_and_mirror_a_frame() -> None:
    roll = [OrientPrediction(2, 0.90, 0.85, (0.02, 0.04, 0.90, 0.04), 0.01)] * 5
    assert smooth_roll(p for p in roll) == smooth_roll(roll)
    with pytest.raises(ValueError, match="4 rotations for 5"):
        smooth_roll(roll, rotations=[0] * 4)
    with pytest.raises(ValueError, match="6 mirrors for 5"):
        smooth_roll(roll, mirrors=[(False, False)] * 6)


def test_a_missing_model_names_the_way_to_get_it(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="download_model"):
        auto_orient(_sky_ground_positive(), path=tmp_path / "none.onnx")


@pytest.mark.parametrize("model", list(MODELS))
def test_a_models_answers_are_read_at_its_temperature(monkeypatch, model: str) -> None:
    """These answers are just too weak to pass the gates as the model gives them."""
    views = np.array([[1.4, 0, 0, 0], [0, 0, 0, 1.4], [0, 0, 1.4, 0], [0, 1.4, 0, 0]], dtype=np.float32)
    session = types.SimpleNamespace(run=lambda _names, _inputs: [views], get_providers=lambda: ["CPUExecutionProvider"])
    asked = []
    monkeypatch.setattr(_model, "_session", lambda file, device: asked.append((file, device)) or session)
    batch = np.zeros((4, 6, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    assert _model.run_model(batch, model).dtype == np.float32
    np.testing.assert_allclose(_model.run_model(batch, model), views / {"lite": 0.8684, "full": 0.7260}[model], rtol=1e-6)

    picture = _sky_ground_positive()
    assert auto_orient(picture, run_logits=lambda _batch: views).unsure
    read = auto_orient(picture, model=model)
    assert not read.unsure and read.turns_ccw == 0
    assert auto_orient(picture, model=model, path="elsewhere.onnx") == read
    assert auto_orient(picture, model=model, device="gpu") == read
    file = str(default_model_path(model))
    assert asked == [(file, "cpu")] * 3 + [("elsewhere.onnx", "cpu"), (file, "gpu")]


def test_the_lite_model_is_the_default(tmp_path, monkeypatch, server) -> None:
    assert default_model_path() == default_model_path("lite") != default_model_path("full")
    download_model(path=tmp_path / "model.onnx")
    assert server.asked == [MODELS["lite"].url]
    asked = []
    monkeypatch.setattr(_predict, "run_model", lambda _batch, *which: asked.append(which) or np.zeros((4, 4), np.float32))
    auto_orient(_sky_ground_positive())
    assert asked == [("lite", None, "cpu")]


def test_another_model_name_is_an_error() -> None:
    flat = np.full((128, 128, 3), 120, dtype=np.uint8)  # blank, so no model would be asked
    for ask in (default_model_path, download_model, lambda name: auto_orient(flat, model=name)):
        with pytest.raises(ValueError, match="only 'lite' and 'full'"):
            ask("medium")


def test_another_device_name_is_an_error() -> None:
    flat = np.full((128, 128, 3), 120, dtype=np.uint8)
    with pytest.raises(ValueError, match="only 'cpu' and 'gpu'"):
        auto_orient(flat, device="cuda")


@pytest.fixture
def fake_runtime(monkeypatch, tmp_path):
    """An ONNX Runtime with Core ML. `made` holds what each session was made with, and `fail(folder)` may raise. A GPU
    that is not in `works` does not start, and the session goes on without it. `strict` counts the sessions that will
    not do the same later."""
    state = types.SimpleNamespace(__version__="1.21.0", made=[], fail=lambda _folder: None, works=list(_model._GPUS), strict=0)
    state.run = lambda *_args: [np.zeros((4, 4), dtype=np.float32)]
    state.load = lambda: None
    state.available = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    state.get_available_providers = lambda: state.available

    class SessionOptions:
        def __init__(self) -> None:
            self.fixed: dict[str, int] = {}

        def add_free_dimension_override_by_name(self, name: str, size: int) -> None:
            self.fixed[name] = size

    def session(model, sess_options, providers):
        state.made.append((sess_options.fixed, providers))
        names = [p if isinstance(p, str) else p[0] for p in providers]
        if names[0] == "CoreMLExecutionProvider":
            assert isinstance(model, bytes)  # from a path, ONNX Runtime would convert it again in each new place
            folder = pathlib.Path(providers[0][1]["ModelCacheDirectory"])
            state.fail(folder)
            (folder / "converted").touch()
        started = [name for name in names if name in [*state.works, "CPUExecutionProvider"]]
        state.load()

        def disable_fallback():
            state.strict += 1

        return types.SimpleNamespace(get_providers=lambda: started, run=lambda *args: state.run(*args), disable_fallback=disable_fallback)

    def start_again():
        monkeypatch.setattr(_model, "_sessions", {})
        state.made.clear()

    state.SessionOptions, state.InferenceSession, state.start_again = SessionOptions, session, start_again
    monkeypatch.setitem(sys.modules, "onnxruntime", state)
    monkeypatch.setenv("HOME", str(tmp_path))
    state.file = tmp_path / "model.onnx"
    state.file.write_bytes(b"model")
    start_again()
    return state


def _folders(runtime) -> list[pathlib.Path]:
    """Where each GPU session was told to keep its converted model."""
    return [pathlib.Path(p[0][1]["ModelCacheDirectory"]) for _fixed, p in runtime.made if p != ["CPUExecutionProvider"]]


needs_file_locks = pytest.mark.skipif(sys.platform == "win32", reason="Core ML is for Macs, and Windows has no fcntl")


@pytest.mark.parametrize("lacks", [{"available": ["CPUExecutionProvider"]}, {"__version__": "1.20.1"}])
def test_the_gpu_is_an_error_where_it_cannot_work(fake_runtime, lacks: dict) -> None:
    vars(fake_runtime).update(lacks)
    with pytest.raises(RuntimeError, match="needs a Mac with ONNX Runtime 1.21 or newer, or a card"):
        _model._session(str(fake_runtime.file), "gpu")
    assert not fake_runtime.made and not _model._sessions
    _model._session(str(fake_runtime.file), "cpu")  # still works


@pytest.mark.parametrize("gpu", ["CUDAExecutionProvider", "DmlExecutionProvider"])
def test_other_gpus_need_no_converted_model(fake_runtime, gpu: str) -> None:
    fake_runtime.available, fake_runtime.__version__ = [gpu, "CPUExecutionProvider"], "1.17.0"
    _model._session(str(fake_runtime.file), "gpu")
    assert fake_runtime.made == [({"batch": 4}, [(gpu, {}), "CPUExecutionProvider"])] and fake_runtime.strict == 1
    assert not (fake_runtime.file.parent / ".cache").exists()


@pytest.mark.parametrize(
    "gpu, name",
    [
        pytest.param("CoreMLExecutionProvider", "Core ML", marks=needs_file_locks),
        ("CUDAExecutionProvider", "CUDA"),
        ("DmlExecutionProvider", "DirectML"),
    ],
)
def test_a_gpu_that_does_not_start_is_an_error(fake_runtime, gpu: str, name: str) -> None:
    """ONNX Runtime itself goes on with the CPU, which would look like a slow GPU."""
    fake_runtime.available, fake_runtime.works = [gpu, "CPUExecutionProvider"], []
    with pytest.raises(RuntimeError, match=f"^{name} cannot run the model .* could not start it .* Use device='cpu'"):
        _model._session(str(fake_runtime.file), "gpu")
    assert not _model._sessions and not list(fake_runtime.file.parent.glob("**/finished"))


@pytest.mark.parametrize("gpu, at_once", [("CUDAExecutionProvider", 2), ("DmlExecutionProvider", 1)])
def test_directml_gets_one_picture_at_a_time(fake_runtime, gpu: str, at_once: int) -> None:
    fake_runtime.available = [gpu, "CPUExecutionProvider"]
    both, running, most = threading.Barrier(2), [], []

    def run(*_args):
        running.append(1)
        try:
            both.wait(10 if at_once == 2 else 0.3)  # until the other picture runs too, if it can
        except threading.BrokenBarrierError:
            pass
        most.append(len(running))
        running.pop()
        return [np.zeros((4, 4), dtype=np.float32)]

    fake_runtime.run = run
    with ThreadPoolExecutor(2) as pool:
        for answer in [pool.submit(_model.run_model, np.zeros(1), "lite", fake_runtime.file, "gpu") for _ in range(2)]:
            assert answer.result(timeout=10).shape == (4, 4)
    assert max(most) == at_once


def test_directml_loads_no_model_while_a_picture_runs(fake_runtime) -> None:
    fake_runtime.available = ["DmlExecutionProvider", "CPUExecutionProvider"]
    other = fake_runtime.file.with_name("other.onnx")
    other.write_bytes(b"other")
    _model._session(str(fake_runtime.file), "gpu")
    running, loaded, during = threading.Event(), threading.Event(), []

    def run(*_args):
        running.set()
        during.append(loaded.wait(0.3))
        return [np.zeros((4, 4), dtype=np.float32)]

    fake_runtime.run, fake_runtime.load = run, loaded.set
    with ThreadPoolExecutor(2) as pool:
        picture = pool.submit(_model.run_model, np.zeros(1), "lite", fake_runtime.file, "gpu")
        assert running.wait(10)
        pool.submit(_model._session, str(other), "gpu").result(timeout=10)
        picture.result(timeout=10)
    assert during == [False] and loaded.is_set()


@pytest.mark.parametrize(
    "gpu", [pytest.param("CoreMLExecutionProvider", marks=needs_file_locks), "CUDAExecutionProvider", "DmlExecutionProvider"]
)
def test_a_gpu_that_fails_later_is_a_runtime_error(fake_runtime, gpu: str) -> None:
    """An app catches one kind of error to go back to the CPU, and ONNX Runtime's own are of other kinds."""
    fake_runtime.available = [gpu, "CPUExecutionProvider"]

    class Fail(Exception):
        pass

    def run(*_args):
        raise Fail("cuDNN is unavailable")

    fake_runtime.run = run
    with pytest.raises(RuntimeError, match="^The GPU cannot run the model: cuDNN is unavailable. Use device='cpu'"):
        _model.run_model(np.zeros(1), "lite", fake_runtime.file, "gpu")
    with pytest.raises(Fail):
        _model.run_model(np.zeros(1), "lite", fake_runtime.file, "cpu")
    assert fake_runtime.strict == 1


@needs_file_locks
def test_the_cpu_and_the_gpu_have_their_own_sessions(fake_runtime) -> None:
    file = str(fake_runtime.file)
    cpu, gpu = _model._session(file, "cpu"), _model._session(file, "gpu")
    assert cpu is not gpu
    assert _model._session(file, "cpu") is cpu and _model._session(file, "gpu") is gpu
    settings = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU", "ModelCacheDirectory": str(_folders(fake_runtime)[0])}
    assert fake_runtime.made == [
        ({}, ["CPUExecutionProvider"]),
        ({"batch": 4}, [("CoreMLExecutionProvider", settings), "CPUExecutionProvider"]),
    ]


@needs_file_locks
def test_each_start_uses_the_model_converted_before(fake_runtime) -> None:
    """macOS caches a converted model by its folder, so a new folder each time would fill the disk."""
    _model._session(str(fake_runtime.file), "gpu")
    (first,) = _folders(fake_runtime)
    assert (first / "converted").is_file()
    fake_runtime.start_again()
    fake_runtime.fail = lambda folder: (folder / "converted").is_file() or pytest.fail("it was thrown away")
    _model._session(str(fake_runtime.file), "gpu")
    assert _folders(fake_runtime) == [first]


@needs_file_locks
def test_the_same_model_in_another_place_uses_the_same_folder(fake_runtime, tmp_path) -> None:
    """Some apps unpack their files to a new folder at each start."""
    elsewhere = tmp_path / "unpacked" / "model.onnx"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(fake_runtime.file.read_bytes())
    _model._session(str(fake_runtime.file), "gpu")
    _model._session(str(elsewhere), "gpu")
    first, second = _folders(fake_runtime)
    assert first == second


@needs_file_locks
def test_another_model_or_runtime_gets_another_folder(fake_runtime) -> None:
    seen = []
    for change in (
        lambda: None,
        lambda: fake_runtime.file.write_bytes(b"another model"),
        lambda: setattr(fake_runtime, "__version__", "1.32.0"),
    ):
        change()
        fake_runtime.start_again()
        _model._session(str(fake_runtime.file), "gpu")
        seen += _folders(fake_runtime)
    assert len(set(seen)) == 3


@needs_file_locks
def test_a_conversion_that_was_cut_short_starts_afresh(fake_runtime) -> None:
    def killed(folder):
        (folder / "half").touch()
        raise KeyboardInterrupt

    fake_runtime.fail = killed
    with pytest.raises(KeyboardInterrupt):
        _model._session(str(fake_runtime.file), "gpu")
    fake_runtime.start_again()
    fake_runtime.fail = lambda folder: not (folder / "half").exists() or pytest.fail("half a model was kept")
    _model._session(str(fake_runtime.file), "gpu")


@needs_file_locks
def test_a_damaged_conversion_is_made_again(fake_runtime) -> None:
    _model._session(str(fake_runtime.file), "gpu")
    fake_runtime.start_again()

    def refuse_the_old_one(folder):
        if (folder / "converted").exists():
            raise OSError("damaged")

    fake_runtime.fail = refuse_the_old_one
    _model._session(str(fake_runtime.file), "gpu")
    assert len(fake_runtime.made) == 2


@needs_file_locks
def test_ctrl_c_keeps_a_good_conversion(fake_runtime) -> None:
    _model._session(str(fake_runtime.file), "gpu")
    (folder,) = _folders(fake_runtime)
    fake_runtime.start_again()

    def interrupt(_folder):
        raise KeyboardInterrupt

    fake_runtime.fail = interrupt
    with pytest.raises(KeyboardInterrupt):
        _model._session(str(fake_runtime.file), "gpu")
    assert (folder / "converted").exists() and (folder.parent / "finished").exists()


@needs_file_locks
def test_a_model_that_core_ml_refuses_is_a_runtime_error(fake_runtime) -> None:
    def refuse(folder):
        (folder / "half").touch()
        raise OSError("the reason")

    fake_runtime.fail = refuse
    with pytest.raises(RuntimeError, match="the reason. Use device='cpu'"):
        _model._session(str(fake_runtime.file), "gpu")
    assert len(fake_runtime.made) == 1 and not _model._sessions
    assert not _folders(fake_runtime)[0].exists()


@needs_file_locks
def test_a_full_disk_is_an_error_before_core_ml_starts(fake_runtime, monkeypatch) -> None:
    """Core ML would end the whole app."""
    _model._session(str(fake_runtime.file), "gpu")
    fake_runtime.start_again()
    monkeypatch.setattr(_model.shutil, "disk_usage", lambda _path: types.SimpleNamespace(free=499_000_000))
    with pytest.raises(RuntimeError, match="less than 500 MB"):
        _model._session(str(fake_runtime.file), "gpu")
    assert not fake_runtime.made


@needs_file_locks
def test_one_process_converts_while_the_others_wait(fake_runtime) -> None:
    inside, most = [], []

    def slow(folder):
        inside.append(folder)
        most.append(len(inside))
        time.sleep(0.1)
        inside.pop()

    fake_runtime.fail = slow
    with ThreadPoolExecutor(3) as pool:  # each opens the lock itself, as another process would
        list(pool.map(lambda _i: _model._gpu_session(fake_runtime, str(fake_runtime.file), fake_runtime.SessionOptions()), range(3)))
    assert most == [1, 1, 1]


@needs_file_locks
def test_a_process_that_never_finishes_is_not_waited_for_for_ever(fake_runtime, monkeypatch) -> None:
    import fcntl

    _model._session(str(fake_runtime.file), "gpu")
    fake_runtime.start_again()
    monkeypatch.setattr(_model, "_CONVERT_WAIT_S", 0.1)
    with open(_folders_on_disk()[0] / "lock") as stuck:
        fcntl.flock(stuck, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="for too long"):
            _model._session(str(fake_runtime.file), "gpu")
    _model._session(str(fake_runtime.file), "gpu")


def _folders_on_disk() -> list[pathlib.Path]:
    return list((pathlib.Path.home() / ".cache" / "photo-upright" / "coreml").iterdir())


@needs_file_locks
def test_converted_models_that_nothing_uses_are_removed(fake_runtime) -> None:
    import fcntl

    folders = []
    for version in ("1.21.0", "1.22.0", "1.23.0", "1.24.0"):
        fake_runtime.__version__ = version
        fake_runtime.start_again()
        _model._session(str(fake_runtime.file), "gpu")
        folders += [folder.parent for folder in _folders(fake_runtime)]
    for folder, days in zip(folders, (31, 29, 31, 31)):
        os.utime(folder / "lock", (time.time() - days * 86400,) * 2)
    fake_runtime.start_again()
    with open(folders[2] / "lock") as in_use:
        fcntl.flock(in_use, fcntl.LOCK_EX)
        _model._session(str(fake_runtime.file), "gpu")
    assert [folder.exists() for folder in folders] == [False, True, True, True]


@needs_file_locks
def test_no_picture_on_the_cpu_waits_for_the_gpu(fake_runtime) -> None:
    file = str(fake_runtime.file)
    started, go_on = threading.Event(), threading.Event()
    fake_runtime.fail = lambda _folder: started.set() or go_on.wait(10)
    with ThreadPoolExecutor(2) as pool:
        gpu = pool.submit(_model._session, file, "gpu")
        try:
            assert started.wait(5)
            assert pool.submit(_model._session, file, "cpu").result(5) is not None
            assert not gpu.done()
        finally:
            go_on.set()


@pytest.fixture
def server(monkeypatch):
    """Serves `data` in place of the release; `asked` holds each address."""
    state = type("Server", (), {"data": b"the model" * 100_000, "asked": []})()

    def urlopen(url, timeout):
        state.asked.append(url)
        return io.BytesIO(state.data)

    monkeypatch.setattr(_model.urllib.request, "urlopen", urlopen)
    checksum = hashlib.sha256(state.data).hexdigest()
    monkeypatch.setattr(_model, "MODELS", {name: dataclasses.replace(m, sha256=checksum) for name, m in MODELS.items()})
    return state


@pytest.mark.parametrize("model", list(MODELS))
def test_the_download_is_checked_and_done_once(tmp_path, server, model: str) -> None:
    path = tmp_path / "deep" / "model.onnx"
    seen: list[tuple[int, int]] = []
    assert download_model(model, path=path, on_progress=lambda done, total: seen.append((done, total))) == path
    assert path.read_bytes() == server.data and seen[-1] == (len(server.data), MODELS[model].bytes)
    assert [p.name for p in path.parent.iterdir()] == ["model.onnx"]
    download_model(model, path=path)
    assert server.asked == [MODELS[model].url]


def test_downloads_at_the_same_time_do_not_disturb_each_other(tmp_path, server, monkeypatch) -> None:
    together = threading.Barrier(4)
    urlopen = _model.urllib.request.urlopen

    def slow_start(url, timeout):
        together.wait(5)
        return urlopen(url, timeout)

    monkeypatch.setattr(_model.urllib.request, "urlopen", slow_start)
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(lambda _i: download_model(path=tmp_path / "model.onnx"), range(4)))
    assert {p.read_bytes() for p in paths} == {server.data}
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


def test_a_download_that_finishes_second_keeps_the_first_one(tmp_path, server, monkeypatch) -> None:
    """Windows refuses to replace a file while another download puts it there."""
    path = tmp_path / "model.onnx"
    refusals = []

    def replace(_part, target):
        refusals.append(target)
        if len(refusals) == 3:
            path.write_bytes(server.data)
        raise PermissionError("in use")

    monkeypatch.setattr(_model.os, "replace", replace)
    assert download_model(path=path) == path
    assert len(refusals) == 3 and [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


def test_a_folder_that_refuses_the_model_is_an_error(tmp_path, server, monkeypatch) -> None:
    def replace(_part, _target):
        raise PermissionError("read only")

    monkeypatch.setattr(_model.os, "replace", replace)
    monkeypatch.setattr(_model.time, "sleep", lambda _s: None)
    with pytest.raises(PermissionError, match="read only"):
        download_model(path=tmp_path / "model.onnx")
    assert not list(tmp_path.iterdir())


def test_a_damaged_download_leaves_nothing_behind(tmp_path, server) -> None:
    server.data = b"cut short"
    with pytest.raises(OSError, match="checksum"):
        download_model(path=tmp_path / "model.onnx")
    assert not list(tmp_path.iterdir())


each_model = pytest.mark.parametrize(
    "model",
    [pytest.param(m, marks=pytest.mark.skipif(not default_model_path(m).is_file(), reason=f"{m} is not downloaded")) for m in MODELS],
)


@each_model
def test_the_released_model_runs(model: str) -> None:
    data = default_model_path(model).read_bytes()
    assert len(data) == MODELS[model].bytes and hashlib.sha256(data).hexdigest() == MODELS[model].sha256
    # The mean of the training pictures: flat, so the model is not asked.
    assert auto_orient(np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 128, dtype=np.uint8), model=model).unsure
    pred = auto_orient(_sky_ground_positive(), model=model)
    assert pred.turns_ccw in (0, 1, 2, 3) and 0.0 <= pred.confidence <= 1.0


@each_model
def test_several_threads_share_the_model(model: str) -> None:
    picture = _sky_ground_positive()
    alone = auto_orient(picture, model=model)
    got: list[OrientPrediction] = []
    threads = [threading.Thread(target=lambda: got.append(auto_orient(picture, model=model))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == [alone] * 6


@each_model
@pytest.mark.skipif(sys.platform != "darwin", reason="only Macs have Core ML")
def test_the_gpu_gives_the_answers_of_the_cpu(model: str) -> None:
    rng = np.random.default_rng(3)
    noise = Image.fromarray(rng.integers(0, 256, (12, 18, 3), dtype=np.uint8)).resize((480, 320), Image.Resampling.BICUBIC)
    pictures = [np.rot90(_sky_ground_positive(), k) for k in range(4)] + [np.asarray(noise)]
    with ThreadPoolExecutor(3) as pool:
        on_gpu = list(pool.map(lambda p: auto_orient(p, model=model, device="gpu"), pictures))
    used = _model._session(str(default_model_path(model)), "gpu")
    assert used.get_providers()[0] == "CoreMLExecutionProvider"
    assert any((folder / "finished").exists() and any((folder / "model").iterdir()) for folder in _folders_on_disk())
    for picture, got in zip(pictures, on_gpu):
        expected = auto_orient(picture, model=model)
        assert (got.turns_ccw, got.unsure) == (expected.turns_ccw, expected.unsure)
        np.testing.assert_allclose(got.probs, expected.probs, atol=1e-3)


def test_usage_reports_are_off_before_onnx_runtime_loads(tmp_path):
    (tmp_path / "onnxruntime.py").write_text(
        "import os\nprint(os.environ.get('ORT_DISABLE_TELEMETRY'))\nclass SessionOptions: pass\ndef InferenceSession(*args, **options): pass\n"
    )
    code = f"import sys; sys.path.insert(0, {str(tmp_path)!r}); from photo_upright import _model; _model._session({__file__!r})"
    env = {name: value for name, value in os.environ.items() if name != "ORT_DISABLE_TELEMETRY"}

    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)

    assert done.stdout.strip() == "1"
