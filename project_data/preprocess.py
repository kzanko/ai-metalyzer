from __future__ import annotations

import numpy as np


# Shared preprocessing constants used by training, live inference, and the
# embedded signal pipeline.
BASELINE_SAMPLES = 30
NORM_START = 20
NORM_END = 200
ADC_MAX_VALUE = 4095.0


def _validate_signal(x: np.ndarray, num_samples: int) -> np.ndarray:
    """Convert input to float32 and validate the expected 1D signal length."""
    arr = np.asarray(x, dtype=np.float32).copy()

    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D signal, got shape={arr.shape}")
    if len(arr) != num_samples:
        raise ValueError(f"Expected {num_samples} samples, got {len(arr)}")

    return arr


def preprocess_norm_v1(x: np.ndarray, num_samples: int = 800) -> np.ndarray:
    """
    Baseline subtraction followed by peak-window normalization.

    Returns one channel with shape: (num_samples,)
    """
    arr = _validate_signal(x, num_samples=num_samples)

    baseline = float(np.mean(arr[:BASELINE_SAMPLES]))
    arr = arr - baseline

    ref = float(np.max(np.abs(arr[NORM_START:NORM_END])))
    arr = arr / (ref + 1e-6)
    return arr.astype(np.float32)


def preprocess_raw_v1(x: np.ndarray, num_samples: int = 800) -> np.ndarray:
    """
    Control variant without centering or normalization.

    Returns one channel with shape: (num_samples,)
    """
    arr = _validate_signal(x, num_samples=num_samples)
    return arr.astype(np.float32)


def preprocess_raw_div4095_v1(x: np.ndarray, num_samples: int = 800) -> np.ndarray:
    """
    Control variant without baseline subtraction or local normalization.

    The signal is converted to float32 and scaled to roughly 0..1 by dividing
    by the maximum 12-bit ADC value.

    Returns one channel with shape: (num_samples,)
    """
    arr = _validate_signal(x, num_samples=num_samples)
    arr = arr / ADC_MAX_VALUE
    return arr.astype(np.float32)


def preprocess_rms_v1(x: np.ndarray, num_samples: int = 800) -> np.ndarray:
    """
    Baseline subtraction followed by RMS normalization.

    Returns one channel with shape: (num_samples,)
    """
    arr = _validate_signal(x, num_samples=num_samples)

    baseline = float(np.mean(arr[:BASELINE_SAMPLES]))
    arr = arr - baseline

    rms = float(np.sqrt(np.mean(arr ** 2)))
    arr = arr / (rms + 1e-6)
    return arr.astype(np.float32)


def preprocess_two_channel_v1(x: np.ndarray, num_samples: int = 800) -> np.ndarray:
    """
    Two-channel model input:
    - channel 1: baseline + peak-window normalization
    - channel 2: baseline + division by 4095 without peak normalization

    Returns shape: (num_samples, 2)
    """
    arr = _validate_signal(x, num_samples=num_samples)

    baseline = float(np.mean(arr[:BASELINE_SAMPLES]))
    centered = arr - baseline

    ref = float(np.max(np.abs(centered[NORM_START:NORM_END])))
    channel_1 = centered / (ref + 1e-6)

    channel_2 = centered / ADC_MAX_VALUE

    return np.stack(
        [channel_1.astype(np.float32), channel_2.astype(np.float32)],
        axis=-1,
    )


def preprocess_two_channel_norm_rms_v1(x: np.ndarray, num_samples: int = 800) -> np.ndarray:
    """
    Two-channel input that combines the two main single-channel variants:
    - channel 1: `preprocess_norm_v1`
    - channel 2: `preprocess_rms_v1`

    This lets the model see both peak-window normalized shape and global
    RMS-normalized energy.

    Returns shape: (num_samples, 2)
    """
    channel_1 = preprocess_norm_v1(x, num_samples=num_samples)
    channel_2 = preprocess_rms_v1(x, num_samples=num_samples)

    return np.stack([channel_1, channel_2], axis=-1).astype(np.float32)


def get_preprocessor(name: str, num_samples: int = 800):
    """Return the selected preprocessing function with `num_samples` bound."""
    normalized = str(name).strip().lower()

    if normalized == "raw_v1":
        return lambda x: preprocess_raw_v1(x, num_samples=num_samples)
    if normalized == "raw_div4095_v1":
        return lambda x: preprocess_raw_div4095_v1(x, num_samples=num_samples)
    if normalized == "norm_v1":
        return lambda x: preprocess_norm_v1(x, num_samples=num_samples)
    if normalized == "rms_v1":
        return lambda x: preprocess_rms_v1(x, num_samples=num_samples)
    if normalized == "two_channel_v1":
        return lambda x: preprocess_two_channel_v1(x, num_samples=num_samples)
    if normalized == "two_channel_norm_rms_v1":
        return lambda x: preprocess_two_channel_norm_rms_v1(x, num_samples=num_samples)

    raise ValueError(f"Unknown preprocessing variant: {name}")


def get_preprocess_metadata(name: str, num_samples: int = 800) -> dict:
    """
    Return preprocessing metadata for `preprocess_config.json` and model input
    shape selection.
    """
    preprocessor = get_preprocessor(name, num_samples=num_samples)
    sample = preprocessor(np.zeros(num_samples, dtype=np.float32))

    if sample.ndim == 1:
        input_mode = "single_channel"
        input_channels = 1
    elif sample.ndim == 2:
        input_mode = "two_channel"
        input_channels = int(sample.shape[1])
    else:
        raise ValueError(f"Unsupported preprocessing output shape: {sample.shape}")

    return {
        "preprocess_name": str(name),
        "num_samples": int(num_samples),
        "baseline_samples": BASELINE_SAMPLES,
        "norm_start": NORM_START,
        "norm_end": NORM_END,
        "input_mode": input_mode,
        "input_channels": input_channels,
        "output_shape": list(sample.shape),
    }
