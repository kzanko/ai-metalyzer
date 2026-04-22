"""
Live serial inference for METALYZER.

What it does:
1. reads the raw 800-sample ESP32 packet using the same protocol as plotter.py
2. applies the preprocessing used during model training
3. loads the .keras model and label map
4. prints the top prediction, confidence, and class probabilities
5. optionally renders a live signal dashboard

Before running:
pip install pyserial numpy matplotlib tensorflow
"""

import json
import os
import threading
import time
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.rcParams["toolbar"] = "None"
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import serial
import tensorflow as tf
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from serial.tools import list_ports

from preprocess import BASELINE_SAMPLES, get_preprocessor, get_preprocess_metadata


# =========================
# SETTINGS
# =========================
# `PORT` can be set manually; otherwise the script tries to find the ESP port.
PORT = None
# Optional hint for computers with multiple serial devices.
PORT_HINT = ""
PORT_ENV_VAR = "METALYZER_PORT"
BAUD_RATE = 2_000_000

SCRIPT_DIR = Path(__file__).resolve().parent
# The selected trained-model folder is the only required manual choice.
MODEL_DIR = SCRIPT_DIR / "models" / "cnn_small_raw_v1"

# Live inference always reads artifacts from one selected experiment.
MODEL_PATH = MODEL_DIR / "metal_model.keras"
LABEL_MAP_PATH = MODEL_DIR / "metal_label_map.json"
MODEL_METRICS_PATH = MODEL_DIR / "model_metrics.json"
PREPROCESS_CONFIG_PATH = MODEL_DIR / "preprocess_config.json"

SMOOTHING_WINDOW = 3   # average the last N predictions
# If `False`, inference and terminal output still run without the dashboard.
SHOW_PLOT = True

UI_INTERVAL_MS = 25
DISPLAY_EASING = 0.85
AXIS_EASING = 0.34
CONF_HISTORY_LEN = 140
PERFORMANCE_MODE = True
STATUS_UPDATE_EVERY = 4

BG = "#07111a"
PANEL = "#0d1722"
PANEL_ALT = "#111f2e"
BORDER = "#25465f"
GRID = "#173247"
TXT = "#e8f3fb"
DIM = "#82a9bf"
CYAN = "#2ed8ff"
GREEN = "#27f2a2"
ORANGE = "#ffb24a"
PINK = "#ff5ca8"
RED = "#ff667a"
TRACK = "#223547"
BAR_COLORS = [CYAN, GREEN, ORANGE, PINK, "#8db6ff", "#7df5d4"]


# =========================
# GLOBAL STATE
# =========================
latest_raw = None
latest_processed = None
latest_probs = None
latest_pred_label = None
latest_conf = None
latest_fs = None
latest_error = None
latest_packet_count = 0
latest_update_time = None
latest_port_name = str(PORT) if PORT else "auto-detect"

data_lock = threading.Lock()
packet_lock = threading.Lock()
prob_history = deque(maxlen=SMOOTHING_WINDOW)
confidence_history = deque(maxlen=CONF_HISTORY_LEN)

latest_packet_raw = None
latest_packet_fs = None
latest_packet_id = 0


# =========================
# PREPROCESSING
# =========================
def load_preprocess_runtime():
    """Read preprocessing metadata from the selected model run."""
    if not PREPROCESS_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Preprocess config does not exist: {PREPROCESS_CONFIG_PATH.resolve()}")

    with open(PREPROCESS_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    cfg_name = str(config.get("preprocess_name", "")).strip()
    if not cfg_name:
        raise ValueError("Preprocess config does not contain 'preprocess_name'.")

    cfg_samples = int(config.get("num_samples", 0))
    if cfg_samples <= 0:
        raise ValueError("Preprocess config does not contain a valid 'num_samples'.")

    preprocess_meta = get_preprocess_metadata(cfg_name, num_samples=cfg_samples)
    preprocess = get_preprocessor(cfg_name, num_samples=cfg_samples)

    cfg_mode = str(config.get("input_mode", "")).strip()
    cfg_channels = int(config.get("input_channels", preprocess_meta["input_channels"]))

    if cfg_mode and cfg_mode != preprocess_meta["input_mode"]:
        raise ValueError(
            f"Preprocessing input mode '{preprocess_meta['input_mode']}' does not match config '{cfg_mode}'."
        )
    if cfg_channels != int(preprocess_meta["input_channels"]):
        raise ValueError(
            f"Input channels {preprocess_meta['input_channels']} do not match model config ({cfg_channels})."
        )

    return {
        "config": config,
        "preprocess_name": cfg_name,
        "num_samples": cfg_samples,
        "preprocess_meta": preprocess_meta,
        "preprocessor": preprocess,
        "input_channels": int(preprocess_meta["input_channels"]),
    }


RUNTIME = load_preprocess_runtime()
PREPROCESS_CONFIG = RUNTIME["config"]
PREPROCESS_NAME = RUNTIME["preprocess_name"]
NUM_SAMPLES = RUNTIME["num_samples"]
PREPROCESS_META = RUNTIME["preprocess_meta"]
PREPROCESSOR = RUNTIME["preprocessor"]
INPUT_CHANNELS = RUNTIME["input_channels"]


# =========================
# MODEL LOADING
# =========================
def load_artifacts():
    # Validate paths early so startup errors are clear.
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model does not exist: {MODEL_PATH.resolve()}")
    if not LABEL_MAP_PATH.exists():
        raise FileNotFoundError(f"Label map does not exist: {LABEL_MAP_PATH.resolve()}")

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        idx_to_label = json.load(f)

    idx_to_label = {int(k): v for k, v in idx_to_label.items()}
    return model, idx_to_label


MODEL, IDX_TO_LABEL = load_artifacts()


def warmup_model():
    # The first dummy call reduces latency for the first real live prediction.
    dummy = np.zeros((1, NUM_SAMPLES, INPUT_CHANNELS), dtype=np.float32)
    _ = MODEL(dummy, training=False).numpy()


warmup_model()


# =========================
# INFERENCE
# =========================
def predict_one(raw_signal: np.ndarray):
    # Full single-sample flow: preprocessing -> model -> prediction smoothing.
    proc = PREPROCESSOR(raw_signal)

    # Input shape depends on whether preprocessing returns one or two channels.
    if proc.ndim == 1:
        x_in = proc.reshape(1, NUM_SAMPLES, 1).astype(np.float32)
    elif proc.ndim == 2:
        x_in = proc.reshape(1, NUM_SAMPLES, proc.shape[1]).astype(np.float32)
    else:
        raise ValueError(f"Unsupported preprocessing output shape: {proc.shape}")

    probs = MODEL(x_in, training=False).numpy()[0].astype(np.float32, copy=False)
    # Averaging recent distributions reduces frame-to-frame jitter.
    prob_history.append(probs)

    smoothed = np.mean(np.stack(prob_history, axis=0), axis=0)
    pred_idx = int(np.argmax(smoothed))
    pred_label = IDX_TO_LABEL[pred_idx]
    confidence = float(smoothed[pred_idx])

    return proc, probs, smoothed, pred_label, confidence


def pretty_label(label: str) -> str:
    return str(label).replace("_", " ")


def load_model_metrics():
    # These metrics are dashboard context only; they do not affect inference.
    # Keep `labels` in the metrics JSON aligned with `metal_label_map.json`.
    if not MODEL_METRICS_PATH.exists():
        return None

    try:
        with open(MODEL_METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[metrics err] {e}")
        return None


def format_metric_summary(metrics: dict | None) -> str:
    if not metrics:
        return "Offline metrics not available."

    summary = metrics.get("summary", {})
    split = metrics.get("split", {})
    test_samples = split.get("test_samples", "?")
    return (
        f"Test acc      {summary.get('accuracy', 0.0) * 100:5.1f}%\n"
        f"Macro F1      {summary.get('macro_f1', 0.0):5.3f}\n"
        f"Precision     {summary.get('macro_precision', 0.0):5.3f}\n"
        f"Recall        {summary.get('macro_recall', 0.0):5.3f}\n"
        f"Test samples  {test_samples}"
    )


def format_confusion_matrix(metrics: dict | None) -> str:
    if not metrics:
        return "Confusion matrix unavailable."

    labels = metrics.get("labels", [])
    matrix = metrics.get("confusion_matrix_normalized") or metrics.get("confusion_matrix")
    if not labels or not matrix:
        return "Confusion matrix unavailable."

    short = [pretty_label(label)[:3] for label in labels]
    header = "t\\p " + " ".join(f"{name:>4s}" for name in short)
    rows = [header]
    for label, row in zip(short, matrix):
        rows.append(f"{label:>4s} " + " ".join(f"{float(val) * 100:4.0f}" for val in row))
    return "\n".join(rows)


def format_top_confusions(metrics: dict | None) -> str:
    if not metrics:
        return "Largest confusions\nNo offline metrics."

    top_items = metrics.get("top_confusions", [])[:2]
    if not top_items:
        return "Largest confusions\nNo major confusions."

    lines = ["Largest confusions"]
    for item in top_items:
        lines.append(
            f"{pretty_label(item['true'])} -> {pretty_label(item['pred'])}   {item['count']}"
        )
    return "\n".join(lines)


def style_panel(ax, title: str, subtitle: str = ""):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.2)

    ax.tick_params(colors=DIM, labelsize=9)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title(title, loc="left", color=TXT, fontsize=12, fontweight="bold", pad=12)

    if subtitle:
        ax.text(
            1.0,
            1.04,
            subtitle,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            color=DIM,
        )


def smooth_step(current, target, alpha):
    # Simple exponential easing makes the animation less jumpy.
    if current is None:
        return target.astype(np.float64, copy=True)
    return current + (target - current) * alpha


def describe_port(port_info) -> str:
    """Return a short serial-port description for diagnostics."""
    parts = [port_info.device]
    if getattr(port_info, "description", None):
        parts.append(str(port_info.description))
    if getattr(port_info, "manufacturer", None):
        parts.append(str(port_info.manufacturer))
    return " | ".join(parts)


def port_match_score(port_info, hint: str = "") -> int:
    """
    Score ESP/USB-serial port candidates.

    A higher score means the port is more likely to be the ESP32 or its UART bridge.
    """
    text = " ".join(
        str(value or "")
        for value in [
            getattr(port_info, "device", ""),
            getattr(port_info, "name", ""),
            getattr(port_info, "description", ""),
            getattr(port_info, "manufacturer", ""),
            getattr(port_info, "product", ""),
            getattr(port_info, "hwid", ""),
        ]
    ).lower()

    score = 0
    vid = getattr(port_info, "vid", None)

    # Strong indicators for ESP32-S3 USB CDC / JTAG serial.
    if vid == 0x303A:
        score += 120
    if "esp32" in text or "espressif" in text:
        score += 100
    if "usb jtag/serial debug unit" in text:
        score += 90

    # Common USB-UART bridges used by ESP projects.
    if vid in {0x10C4, 0x1A86, 0x0403, 0x067B}:
        score += 15
    if any(token in text for token in ["cp210", "ch340", "wch", "ftdi", "usb serial", "uart bridge"]):
        score += 15

    # A user hint helps disambiguate multiple devices on the same computer.
    if hint and hint in text:
        score += 40

    return score


def resolve_serial_port() -> str:
    """
    Find the ESP serial port.

    Priority order:
    1. environment override (`METALYZER_PORT`)
    2. manually configured `PORT`
    3. match by `PORT_HINT`
    4. automatic detection by VID/PID/description
    5. if there is only one port, use it
    """
    env_override = os.environ.get(PORT_ENV_VAR, "").strip()
    if env_override:
        return env_override

    if PORT:
        return str(PORT).strip()

    ports = list(list_ports.comports())
    if not ports:
        raise RuntimeError("No serial ports found.")

    hint = str(PORT_HINT or "").strip().lower()
    scored = sorted(
        ((port_match_score(port_info, hint=hint), port_info) for port_info in ports),
        key=lambda item: (item[0], item[1].device),
        reverse=True,
    )

    if len(ports) == 1:
        return ports[0].device

    top_score, top_port = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else -1

    # Use the port when it is clearly identified or clearly better than the others.
    if top_score >= 90:
        return top_port.device
    if top_score > 0 and top_score > second_score:
        return top_port.device

    candidates_text = "\n".join(f"  - {describe_port(port_info)}" for _, port_info in scored)
    raise RuntimeError(
        "Automatic detection could not uniquely select the ESP serial port.\n"
        f"Detected ports:\n{candidates_text}\n"
        "Set `PORT`, `PORT_HINT`, or the `METALYZER_PORT` environment variable."
    )


# =========================
# SERIAL WORKER
# =========================
def serial_worker():
    global latest_error, latest_packet_count
    global latest_packet_raw, latest_packet_fs, latest_packet_id, latest_port_name

    marker = b"CAS:"
    mlen = len(marker)
    need = NUM_SAMPLES * 2
    max_buf = need * 4 + 256

    while True:
        ser = None
        active_port = None
        try:
            active_port = resolve_serial_port()
            ser = serial.Serial(active_port, BAUD_RATE, timeout=0.02)
            ser.setDTR(False)
            ser.setRTS(False)

            with data_lock:
                latest_error = None
                latest_port_name = active_port
            print(f"[OK] Serial worker running on {active_port} @ {BAUD_RATE}")

            buf = bytearray()

            while True:
                # Read the serial stream without blocking the other threads.
                waiting = ser.in_waiting
                if waiting > 0:
                    buf += ser.read(waiting)
                else:
                    time.sleep(0.0005)
                    continue

                if len(buf) > max_buf:
                    # If the buffer grows too large, keep only the newest useful chunk.
                    last_m = buf.rfind(marker)
                    if last_m != -1:
                        buf = buf[last_m:]
                    else:
                        buf = buf[-max_buf:]

                pos = buf.rfind(marker)
                if pos == -1:
                    continue

                tail = buf[pos + mlen:]
                nl = tail.find(b"\n")
                if nl == -1:
                    continue

                payload = tail[nl + 1:]
                if len(payload) < need:
                    continue

                arr = np.frombuffer(payload[:need], dtype="<u2").astype(np.float32)

                fs_value = None
                cas_line = tail[:nl].decode("ascii", errors="ignore").strip()
                try:
                    parsed_fs = float(cas_line)
                    if 800_000 < parsed_fs < 2_000_000:
                        # Filter unrealistic sample-rate values.
                        fs_value = parsed_fs
                except Exception:
                    pass

                with packet_lock:
                    # Publish only the newest available packet.
                    latest_packet_raw = arr
                    if fs_value is not None:
                        latest_packet_fs = fs_value
                    latest_packet_id += 1

                with data_lock:
                    latest_error = None
                    latest_packet_count += 1
                    latest_port_name = active_port

                consumed = pos + mlen + nl + 1 + need
                buf = buf[consumed:]
        except Exception as e:
            with data_lock:
                latest_error = f"Serial worker error: {e}"
            print(f"[serial err] {e}")
            try:
                if ser is not None:
                    ser.close()
            except Exception:
                pass
            time.sleep(1.0)


def inference_worker():
    global latest_raw, latest_processed, latest_probs, latest_pred_label, latest_conf
    global latest_fs, latest_error, latest_update_time

    last_seen_packet_id = 0

    while True:
        with packet_lock:
            packet_id = latest_packet_id
            if packet_id == last_seen_packet_id or latest_packet_raw is None:
                packet = None
                fs_value = None
            else:
                packet = latest_packet_raw.copy()
                fs_value = latest_packet_fs
                last_seen_packet_id = packet_id

        if packet is None:
            time.sleep(0.001)
            continue

        try:
            # Consume the newest packet and update shared UI state.
            processed, _probs_raw, probs_smooth, pred_label, conf = predict_one(packet)

            with data_lock:
                latest_raw = packet
                latest_processed = processed
                latest_probs = probs_smooth
                latest_pred_label = pred_label
                latest_conf = conf
                if fs_value is not None:
                    latest_fs = fs_value
                latest_error = None
                latest_update_time = time.perf_counter()
                # Confidence history feeds the small trend plot in the status panel.
                confidence_history.append(conf)
        except Exception as e:
            with data_lock:
                latest_error = f"Inference worker error: {e}"
            print(f"[infer err] {e}")
            time.sleep(0.005)


# =========================
# TERMINAL OUTPUT
# =========================
def print_worker():
    last_signature = None
    while True:
        time.sleep(0.20)
        with data_lock:
            if latest_probs is None:
                continue
            probs = latest_probs.copy()
            pred = latest_pred_label
            conf = latest_conf

        signature = (pred, round(conf, 4))
        if signature == last_signature:
            # Skip duplicate output so the terminal stays readable.
            continue
        last_signature = signature

        ranking = np.argsort(probs)[::-1]
        print("\n" + "=" * 60)
        print(f"PREDICTION: {pred}")
        print(f"CONFIDENCE: {conf * 100:.2f} %")
        print("PROBABILITIES:")
        for idx in ranking:
            label = IDX_TO_LABEL[int(idx)]
            print(f"  {label:>10s} : {probs[idx] * 100:6.2f} %")


# =========================
# LIVE PLOT
# =========================
def run_plot():
    matplotlib.rcParams["font.family"] = "DejaVu Sans"

    label_names = [pretty_label(IDX_TO_LABEL[i]) for i in range(len(IDX_TO_LABEL))]
    x = np.arange(NUM_SAMPLES)
    num_classes = len(label_names)
    # Offline metrics are informational only.
    model_metrics = load_model_metrics()

    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    fig.canvas.manager.set_window_title("METALYZER Live AI Inference")

    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        width_ratios=[1.45, 1.10, 1.35],
        height_ratios=[1.0, 1.0],
        left=0.045,
        right=0.975,
        top=0.90,
        bottom=0.07,
        wspace=0.18,
        hspace=0.26,
    )

    ax_signal = fig.add_subplot(gs[0, :2])
    ax_probs = fig.add_subplot(gs[1, :2])
    ax_status = fig.add_subplot(gs[:, 2])

    # Dashboard panels: signal, probabilities, and status / metrics.
    style_panel(ax_signal, "Raw signal", "incoming ADC waveform")
    style_panel(ax_probs, "Class probabilities", "smoothed model output")
    style_panel(ax_status, "Inference status", "live prediction and offline model metrics")

    fig.text(
        0.045,
        0.955,
        "METALYZER  |  Live AI inference dashboard",
        color=TXT,
        fontsize=19,
        fontweight="bold",
        ha="left",
    )
    # With `blit=True`, dynamic text needs a valid Matplotlib axes owner.
    subtitle_text = ax_signal.text(
        0.045,
        0.925,
        (
            f"ESP32 live stream  |  {latest_port_name} @ {BAUD_RATE/1e6:.1f} Mbaud"
            f"  |  {NUM_SAMPLES} samples  |  {MODEL_DIR.name}"
        ),
        transform=fig.transFigure,
        color=DIM,
        fontsize=10,
        ha="left",
        va="center",
        clip_on=False,
    )

    raw_glow, = ax_signal.plot(x, np.zeros(NUM_SAMPLES), color=CYAN, lw=4.5, alpha=0.08 if PERFORMANCE_MODE else 0.14)
    raw_line, = ax_signal.plot(x, np.zeros(NUM_SAMPLES), color=CYAN, lw=1.9)
    raw_peak, = ax_signal.plot([], [], marker="o", ms=7, mec="white", mew=0.8, color=CYAN)
    raw_baseline = ax_signal.axhline(0.0, color=DIM, lw=1.0, ls=":", alpha=0.55)
    ax_signal.set_xlim(0, NUM_SAMPLES - 1)
    ax_signal.set_ylim(0, 4095)
    ax_signal.set_xlabel("Sample index", color=DIM)
    ax_signal.set_ylabel("ADC amplitude", color=DIM)
    raw_info = ax_signal.text(
        0.015,
        0.965,
        "Waiting for serial data...",
        transform=ax_signal.transAxes,
        va="top",
        ha="left",
        color=TXT,
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=PANEL_ALT, edgecolor=BORDER, alpha=0.92),
    )

    ypos = np.arange(num_classes)
    ax_probs.barh(ypos, np.ones(num_classes), color=TRACK, edgecolor="none", height=0.70, alpha=0.55)
    bars = ax_probs.barh(ypos, np.zeros(num_classes), color=BAR_COLORS[:num_classes], edgecolor="none", height=0.48)
    ax_probs.set_yticks(ypos, label_names)
    ax_probs.invert_yaxis()
    ax_probs.set_xlim(0.0, 1.0)
    ax_probs.set_xlabel("Probability", color=DIM)
    ax_probs.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    value_labels = [
        ax_probs.text(
            0.02,
            y,
            "0.0%",
            va="center",
            ha="left",
            color=TXT,
            fontsize=10,
            fontweight="bold",
        )
        for y in ypos
    ]

    ax_status.set_xlim(0, 1)
    ax_status.set_ylim(0, 1)
    ax_status.set_xticks([])
    ax_status.set_yticks([])
    ax_status.grid(False)

    badge_text = ax_status.text(
        0.94,
        0.935,
        "WAITING",
        ha="right",
        va="center",
        fontsize=9,
        fontweight="bold",
        color=TXT,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=TRACK, edgecolor=BORDER),
    )
    pred_text = ax_status.text(0.07, 0.86, "--", color=TXT, fontsize=26, fontweight="bold", ha="left")
    conf_text = ax_status.text(0.07, 0.78, "0.0% confidence", color=DIM, fontsize=12, ha="left")

    gauge_bg = Rectangle((0.07, 0.71), 0.86, 0.055, facecolor=TRACK, edgecolor=BORDER, linewidth=1.0)
    gauge_fill = Rectangle((0.07, 0.71), 0.0, 0.055, facecolor=CYAN, edgecolor="none")
    ax_status.add_patch(gauge_bg)
    ax_status.add_patch(gauge_fill)

    live_text = ax_status.text(
        0.07,
        0.65,
        "Waiting for signal...",
        color=TXT,
        fontsize=9.5,
        ha="left",
        va="top",
        linespacing=1.38,
    )
    ranking_text = ax_status.text(
        0.07,
        0.555,
        "",
        color=DIM,
        fontsize=9.2,
        ha="left",
        va="top",
        linespacing=1.26,
    )

    ax_status.text(
        0.07,
        0.322,
        "Offline model metrics",
        color=TXT,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="top",
    )
    ax_status.text(
        0.07,
        0.294,
        format_metric_summary(model_metrics),
        color=DIM,
        fontsize=8.8,
        ha="left",
        va="top",
        fontfamily="DejaVu Sans Mono",
        linespacing=1.34,
    )
    ax_status.text(
        0.07,
        0.165,
        format_top_confusions(model_metrics),
        color=TXT,
        fontsize=8.1,
        ha="left",
        va="top",
        fontfamily="DejaVu Sans Mono",
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL_ALT, edgecolor=BORDER, alpha=0.82),
    )
    ax_status.text(
        0.53,
        0.322,
        "Confusion matrix",
        color=TXT,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="top",
    )
    ax_status.text(
        0.53,
        0.296,
        "[% by true class]",
        color=DIM,
        fontsize=8.4,
        ha="left",
        va="top",
    )
    ax_status.text(
        0.53,
        0.272,
        format_confusion_matrix(model_metrics),
        color=DIM,
        fontsize=8.5,
        ha="left",
        va="top",
        fontfamily="DejaVu Sans Mono",
        linespacing=1.12,
    )

    ax_status.text(
        0.07,
        0.435,
        "Confidence trend",
        color=DIM,
        fontsize=8.5,
        ha="left",
        va="bottom",
    )
    ax_trend = ax_status.inset_axes([0.07, 0.355, 0.86, 0.075])
    ax_trend.set_facecolor(PANEL_ALT)
    for spine in ax_trend.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.0)
    ax_trend.set_xlim(0, CONF_HISTORY_LEN - 1)
    ax_trend.set_ylim(0.0, 1.0)
    ax_trend.set_xticks([])
    ax_trend.set_yticks([0.0, 0.5, 1.0])
    ax_trend.tick_params(colors=DIM, labelsize=7)
    ax_trend.grid(True, color=GRID, linestyle="--", linewidth=0.6, alpha=0.55)
    trend_glow, = ax_trend.plot([], [], color=CYAN, lw=5.5, alpha=0.12)
    trend_line, = ax_trend.plot([], [], color=CYAN, lw=1.6)
    trend_point, = ax_trend.plot([], [], marker="o", ms=4.5, color=CYAN)

    display = {
        "raw": None,
        "probs": np.zeros(num_classes, dtype=np.float64),
        "conf": 0.0,
    }
    frame_counter = {"value": 0}

    animated_artists = [
        subtitle_text,
        raw_glow,
        raw_line,
        raw_peak,
        raw_baseline,
        raw_info,
        badge_text,
        pred_text,
        conf_text,
        gauge_fill,
        live_text,
        ranking_text,
        trend_glow,
        trend_line,
        trend_point,
        *bars,
        *value_labels,
    ]

    for artist in animated_artists:
        artist.set_animated(True)

    def update(_frame):
        frame_counter["value"] += 1
        # Refresh text status less often than the plotted curves.
        refresh_status = (frame_counter["value"] % STATUS_UPDATE_EVERY) == 0

        with data_lock:
            error = latest_error
            has_data = latest_raw is not None and latest_probs is not None
            if has_data:
                raw = latest_raw.copy()
                probs = latest_probs.copy()
                pred = latest_pred_label
                conf = float(latest_conf)
                fs = latest_fs
                packet_count = latest_packet_count
                update_time = latest_update_time
                port_name = latest_port_name
                conf_hist = np.asarray(confidence_history, dtype=np.float32)
            else:
                raw = None
                probs = None
                pred = None
                conf = 0.0
                fs = latest_fs
                packet_count = latest_packet_count
                update_time = latest_update_time
                port_name = latest_port_name
                conf_hist = np.asarray(confidence_history, dtype=np.float32)

        pulse = 0.55 + 0.45 * (0.5 + 0.5 * np.sin(time.perf_counter() * 2.2))
        port_display = str(port_name or "auto-detect")

        if refresh_status:
            subtitle_text.set_text(
                f"ESP32 live stream  |  {port_display} @ {BAUD_RATE/1e6:.1f} Mbaud"
                f"  |  {NUM_SAMPLES} samples  |  {MODEL_DIR.name}"
            )

        if has_data:
            # Smooth display transitions for a calmer visual readout.
            display["raw"] = smooth_step(display["raw"], raw, DISPLAY_EASING)
            display["probs"] = smooth_step(display["probs"], probs.astype(np.float64), DISPLAY_EASING)
            display["conf"] += (conf - display["conf"]) * DISPLAY_EASING

            raw_glow.set_ydata(display["raw"])
            raw_line.set_ydata(display["raw"])
            baseline = float(np.mean(raw[:BASELINE_SAMPLES]))
            raw_baseline.set_ydata([baseline, baseline])
            peak_idx = int(np.argmax(raw))
            raw_peak.set_data([peak_idx], [display["raw"][peak_idx]])

            pred_idx = int(np.argmax(display["probs"]))
            for i, bar in enumerate(bars):
                prob = float(display["probs"][i])
                is_top = i == pred_idx
                color = BAR_COLORS[i % len(BAR_COLORS)]
                bar.set_width(prob)
                bar.set_color(color if not is_top else ORANGE)
                bar.set_alpha(1.0 if is_top else 0.82)

                if prob > 0.16:
                    value_labels[i].set_x(min(prob - 0.02, 0.95))
                    value_labels[i].set_ha("right")
                else:
                    value_labels[i].set_x(min(prob + 0.02, 0.95))
                    value_labels[i].set_ha("left")
                value_labels[i].set_text(f"{prob * 100:.1f}%")
                value_labels[i].set_color(BG if prob > 0.36 else TXT)

            fs_txt = f"{fs / 1e3:.1f} kHz" if fs is not None else "unknown"
            age_ms = (time.perf_counter() - update_time) * 1000.0 if update_time is not None else 0.0

            pred_text.set_text(pretty_label(pred))
            conf_text.set_text(f"{display['conf'] * 100:.1f}% confidence")
            gauge_fill.set_width(max(min(display["conf"], 1.0), 0.02))
            gauge_fill.set_facecolor(ORANGE if display["conf"] >= 0.7 else CYAN)

            if error:
                badge_text.set_text("WARNING")
                badge_text.set_bbox(dict(boxstyle="round,pad=0.32", facecolor="#41222a", edgecolor=RED))
            else:
                badge_text.set_text("LIVE")
                badge_text.set_bbox(dict(boxstyle="round,pad=0.32", facecolor="#143427", edgecolor=GREEN))

            if refresh_status:
                raw_info.set_text(
                    f"Peak at sample {peak_idx}\n"
                    f"Range {np.ptp(raw):.0f} LSB\n"
                    f"Baseline {baseline:.0f} LSB"
                )
                live_text.set_text(
                    f"Port            {port_display}\n"
                    f"Sampling rate   {fs_txt}\n"
                    f"Packets         {packet_count}\n"
                    f"UI refresh      {UI_INTERVAL_MS} ms\n"
                    f"Last update     {age_ms:5.1f} ms ago"
                )

                ranking = np.argsort(display["probs"])[::-1][:3]
                ranking_lines = [
                    f"{rank + 1}. {label_names[idx]}  {display['probs'][idx] * 100:5.1f}%"
                    for rank, idx in enumerate(ranking)
                ]
                ranking_text.set_text("Top classes\n" + "\n".join(ranking_lines))
        else:
            # Keep the dashboard alive and explicit while waiting for data.
            wait_text = "Serial error" if error else "Waiting for serial data"
            gauge_fill.set_width(0.14 + 0.08 * pulse)
            gauge_fill.set_facecolor(CYAN if not error else RED)
            badge_text.set_text("ERROR" if error else "WAITING")
            badge_text.set_bbox(
                dict(
                    boxstyle="round,pad=0.32",
                    facecolor=TRACK if not error else "#41222a",
                    edgecolor=BORDER if not error else RED,
                )
            )
            if refresh_status:
                raw_info.set_text(wait_text if not error else f"{wait_text}\n{error}")
                pred_text.set_text("No signal")
                conf_text.set_text("Connect serial stream to start")
                live_text.set_text(
                    f"Port            {port_display}\n"
                    f"Baud            {BAUD_RATE:,}\n"
                    f"Preprocess      {PREPROCESS_NAME}\n"
                    f"Smoothing       {SMOOTHING_WINDOW} frames\n"
                    f"Status          {'serial error' if error else 'idle'}"
                )
                ranking_text.set_text("Top classes\nWaiting for model output...")

        if conf_hist.size > 0:
            hist_x = np.arange(conf_hist.size)
            trend_glow.set_data(hist_x, conf_hist)
            trend_line.set_data(hist_x, conf_hist)
            trend_point.set_data([hist_x[-1]], [conf_hist[-1]])
        else:
            trend_glow.set_data([], [])
            trend_line.set_data([], [])
            trend_point.set_data([], [])

        return animated_artists

    ani = animation.FuncAnimation(fig, update, interval=UI_INTERVAL_MS, blit=True, cache_frame_data=False)
    fig._ani = ani
    plt.show()


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    # Runtime architecture:
    # - serial_worker reads ESP32 packets
    # - inference_worker computes AI predictions
    # - print_worker writes prediction changes to the terminal
    # - the main thread renders the dashboard
    t_serial = threading.Thread(target=serial_worker, daemon=True)
    t_infer = threading.Thread(target=inference_worker, daemon=True)
    t_print = threading.Thread(target=print_worker, daemon=True)

    t_serial.start()
    t_infer.start()
    t_print.start()

    if SHOW_PLOT:
        run_plot()
    else:
        while True:
            time.sleep(1)
