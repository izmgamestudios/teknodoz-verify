"""ReStraV inference wrapper.

Heavy dependencies (torch, DINOv2) are imported lazily, so the web UI starts
instantly and the model loads once on the first request.

Weights are resolved in this order:
1. Local directory TEKNODOZ_WEIGHTS_DIR (default: ./weights)
2. Hugging Face Hub model repo TEKNODOZ_MODEL_REPO (e.g. "teknodoz/restrav-mlp")

Expected files: model.pt, mean.npy, std.npy, best_tau.npy (from restrav/train.py).
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

WEIGHT_FILES = ("model.pt", "mean.npy", "std.npy", "best_tau.npy")
REQUIRED_WEIGHT_FILES = ("model.pt", "mean.npy", "std.npy")
DEFAULT_TAU = 0.5
UNCERTAIN_MARGIN = 0.10

_ROOT = Path(__file__).resolve().parent.parent
_RESTRAV_DIR = _ROOT / "restrav"


class ModelUnavailable(RuntimeError):
    """Raised when trained weights cannot be found. Message is user-facing."""


@dataclass(frozen=True)
class Verdict:
    label: str  # "REAL" | "AI" | "UNCERTAIN"
    prob_real: float
    tau: float

    @property
    def prob_ai(self) -> float:
        return 1.0 - self.prob_real

    @property
    def authenticity_score(self) -> int:
        """0-100 score shown to users: higher means more likely a real camera video."""
        return round(self.prob_real * 100)


def decide(prob_real: float, tau: float, margin: float = UNCERTAIN_MARGIN) -> Verdict:
    """Turn the classifier probability into a user-facing verdict.

    The MLP outputs P(real); upstream picks tau* by maximizing F1 on the training
    set. Scores within `margin` of tau are reported as UNCERTAIN instead of
    forcing a binary answer users might over-trust.
    """
    prob_real = min(max(float(prob_real), 0.0), 1.0)
    if abs(prob_real - tau) < margin:
        label = "UNCERTAIN"
    elif prob_real >= tau:
        label = "REAL"
    else:
        label = "AI"
    return Verdict(label=label, prob_real=prob_real, tau=float(tau))


def _weights_dir() -> Path:
    local = Path(os.getenv("TEKNODOZ_WEIGHTS_DIR", _ROOT / "weights"))
    if all((local / name).is_file() for name in REQUIRED_WEIGHT_FILES):
        return local

    repo_id = os.getenv("TEKNODOZ_MODEL_REPO", "").strip()
    if repo_id:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo_id=repo_id, allow_patterns=list(WEIGHT_FILES))
        return Path(path)

    raise ModelUnavailable(
        "Model ağırlıkları bulunamadı. restrav/train.py ile eğitip dosyaları weights/ klasörüne "
        "koyun ya da TEKNODOZ_MODEL_REPO ortam değişkenini ayarlayın."
    )


class Detector:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False

    def _load(self) -> None:
        import numpy as np
        import torch
        import torch.nn as nn

        if str(_RESTRAV_DIR) not in sys.path:
            sys.path.insert(0, str(_RESTRAV_DIR))
        import dinov2_features as d2  # noqa: E402  (loads DINOv2 via torch.hub)

        class MLP(nn.Module):
            def __init__(self, in_dim: int = 21, h1: int = 64, h2: int = 32) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, h1),
                    nn.ReLU(),
                    nn.Linear(h1, h2),
                    nn.ReLU(),
                    nn.Linear(h2, 1),
                )

            def forward(self, x):
                return self.net(x)

        weights = _weights_dir()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MLP()
        model.load_state_dict(torch.load(weights / "model.pt", map_location=device, weights_only=True))
        model.to(device).eval()

        tau_path = weights / "best_tau.npy"
        self._np, self._torch, self._d2 = np, torch, d2
        self._model, self._device = model, device
        self._mean = np.load(weights / "mean.npy").squeeze()
        self._std = np.load(weights / "std.npy").squeeze()
        self._tau = float(np.load(tau_path)) if tau_path.is_file() else DEFAULT_TAU
        self._loaded = True

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if not self._loaded:
                self._load()

    def predict(self, video_path: str) -> Verdict:
        self.ensure_loaded()
        np, torch, d2 = self._np, self._torch, self._d2

        with torch.no_grad():
            z = d2.extract_dinov2_embeddings([video_path], device=self._device)
            features = d2.features_from_Z(z)
            if isinstance(features, torch.Tensor):
                features = features.cpu().numpy()
            x = ((features - self._mean) / self._std).astype(np.float32)
            x_tensor = torch.from_numpy(x).reshape(1, -1).to(self._device)
            prob_real = torch.sigmoid(self._model(x_tensor)).item()

        return decide(prob_real, self._tau)


_detector: Detector | None = None


def get_detector() -> Detector:
    global _detector
    if _detector is None:
        _detector = Detector()
    return _detector
