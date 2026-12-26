"""Tells how many quarter turns a scanned film photo needs to stand upright, or that it cannot tell."""

from photo_upright._model import (
    MODEL_BYTES,
    MODEL_FILE,
    MODEL_SHA256,
    MODEL_URL,
    MODEL_VERSION,
    default_model_path,
    download_model,
)
from photo_upright._predict import OrientPrediction, auto_orient
from photo_upright._roll import smooth_roll

__all__ = [
    "MODEL_BYTES",
    "MODEL_FILE",
    "MODEL_SHA256",
    "MODEL_URL",
    "MODEL_VERSION",
    "OrientPrediction",
    "auto_orient",
    "default_model_path",
    "download_model",
    "smooth_roll",
]
