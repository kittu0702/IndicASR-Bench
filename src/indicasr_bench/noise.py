"""Audio perturbations for robustness testing."""
from __future__ import annotations

import numpy as np


def add_noise_at_snr(audio: np.ndarray, snr_db: float, seed: int = 0, noise: np.ndarray | None = None) -> np.ndarray:
    """Mix noise into `audio` at a target signal-to-noise ratio (dB).

    If `noise` is None, white Gaussian noise is used. A recorded noise clip
    (traffic, crowd, fan) is tiled or cropped to the audio length.
    """
    audio = np.asarray(audio, dtype=np.float32)
    rng = np.random.default_rng(seed)
    if noise is None:
        noise = rng.standard_normal(len(audio)).astype(np.float32)
    else:
        noise = np.asarray(noise, dtype=np.float32)
        reps = int(np.ceil(len(audio) / max(len(noise), 1)))
        noise = np.tile(noise, reps)[: len(audio)]
    p_signal = float(np.mean(audio**2)) + 1e-12
    p_noise = float(np.mean(noise**2)) + 1e-12
    scale = np.sqrt(p_signal / (p_noise * 10 ** (snr_db / 10)))
    mixed = audio + scale * noise
    peak = float(np.max(np.abs(mixed))) or 1.0
    return (mixed / peak if peak > 1.0 else mixed).astype(np.float32)
