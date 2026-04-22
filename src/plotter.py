"""
METALYZER - Clean Signal Dashboard
ESP32-S3  |  Induction Pulse Analyzer

Four panels: I/Q phase trace | time signal | FFT spectrum | decay-tail zoom
"""

import os
import serial
import struct
import threading
import numpy as np
import matplotlib
matplotlib.rcParams['toolbar'] = 'None'
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
from matplotlib.ticker import EngFormatter
from matplotlib.widgets import Slider
from serial.tools import list_ports



SAMPLE_RATE = 937500   # fallback; overwritten by the first valid packet
actual_sample_rate = SAMPLE_RATE
# Settings
# Set `PORT` manually when needed; otherwise the script auto-detects the ESP port.
PORT        = None
PORT_HINT   = ''
PORT_ENV_VAR = 'METALYZER_PORT'
BAUD_RATE   = 2_000_000
NUM_SAMPLES = 800


# Colors
BG     = '#060b0f'
PANEL  = '#090e13'
GRID   = '#0c1e2e'
BORDER = '#0e3248'
CYAN   = '#00d8ff'
GREEN  = '#00ff9d'
PINK   = '#ff3dac'
GOLD   = '#ffc94d'
ORANGE = '#ff8c42'
DIMTXT = '#2a5068'
TXT    = '#7ab8cc'

# Initial zoom settings.
zoom_start  = NUM_SAMPLES // 2   # start in the middle
zoom_window = NUM_SAMPLES // 4   # show one quarter

# Serial worker state
latest_data = None
data_lock   = threading.Lock()
latest_port_name = str(PORT) if PORT else 'auto-detect'


def describe_port(port_info):
    parts = [port_info.device]
    if getattr(port_info, 'description', None):
        parts.append(str(port_info.description))
    if getattr(port_info, 'manufacturer', None):
        parts.append(str(port_info.manufacturer))
    return " | ".join(parts)


def port_match_score(port_info, hint: str = '') -> int:
    text = " ".join(
        str(value or '')
        for value in [
            getattr(port_info, 'device', ''),
            getattr(port_info, 'name', ''),
            getattr(port_info, 'description', ''),
            getattr(port_info, 'manufacturer', ''),
            getattr(port_info, 'product', ''),
            getattr(port_info, 'hwid', ''),
        ]
    ).lower()

    score = 0
    vid = getattr(port_info, 'vid', None)

    if vid == 0x303A:
        score += 120
    if 'esp32' in text or 'espressif' in text:
        score += 100
    if 'usb jtag/serial debug unit' in text:
        score += 90

    if vid in {0x10C4, 0x1A86, 0x0403, 0x067B}:
        score += 15
    if any(token in text for token in ['cp210', 'ch340', 'wch', 'ftdi', 'usb serial', 'uart bridge']):
        score += 15

    if hint and hint in text:
        score += 40

    return score


def resolve_serial_port() -> str:
    env_override = os.environ.get(PORT_ENV_VAR, '').strip()
    if env_override:
        return env_override

    if PORT:
        return str(PORT).strip()

    ports = list(list_ports.comports())
    if not ports:
        raise RuntimeError('No serial ports found.')

    hint = str(PORT_HINT or '').strip().lower()
    scored = sorted(
        ((port_match_score(port_info, hint=hint), port_info) for port_info in ports),
        key=lambda item: (item[0], item[1].device),
        reverse=True,
    )

    if len(ports) == 1:
        return ports[0].device

    top_score, top_port = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else -1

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

def serial_worker():
    global latest_data, actual_sample_rate, latest_port_name, PORT
    import time as _t
    try:
        active_port = resolve_serial_port()
        ser = serial.Serial(active_port, BAUD_RATE, timeout=0.02)
        ser.setDTR(False)
        ser.setRTS(False)
        PORT = active_port
        latest_port_name = active_port
    except Exception as e:
        print(f"[ERR] {e}")
        return

    print(f"[OK] Serial worker running on {PORT}")

    MARKER  = b'CAS:'
    MLEN    = len(MARKER)
    NEED    = NUM_SAMPLES * 2
    MAX_BUF = NEED * 4 + 256
    buf     = bytearray()

    while True:
        try:
            # Continuously keep the latest complete ESP32 packet.
            waiting = ser.in_waiting
            if waiting > 0:
                buf += ser.read(waiting)
            else:
                _t.sleep(0.0005)
                continue

            if len(buf) > MAX_BUF:
                # If the buffer grows too large, keep only the newest useful packet.
                last_m = buf.rfind(MARKER)
                if last_m != -1:
                    buf = buf[last_m:]
                else:
                    buf = buf[-MAX_BUF:]

            pos = buf.rfind(MARKER)
            if pos == -1:
                continue

            tail = buf[pos + MLEN:]
            nl = tail.find(b'\n')
            if nl == -1:
                continue

            payload = tail[nl + 1:]
            if len(payload) < NEED:
                continue

            raw = bytes(payload[:NEED])
            arr = np.array(struct.unpack(f'<{NUM_SAMPLES}H', raw), dtype=np.float32)

            cas_line = tail[:nl].decode('ascii', errors='ignore').strip()
            try:
                parsed_fs = float(cas_line)
                if 800_000 < parsed_fs < 2_000_000:
                    with data_lock:
                        latest_data = arr
                        # Use the measured sample rate from the packet.
                        actual_sample_rate = parsed_fs
            except:
                with data_lock:
                    latest_data = arr
            consumed = pos + MLEN + nl + 1 + NEED
            buf = buf[consumed:]

        except Exception as e:
            print(f"[serial err] {e}")
            buf = bytearray()
            _t.sleep(0.005)

t_serial = threading.Thread(target=serial_worker, daemon=True)
t_serial.start()

# Figure layout
fig = plt.figure(figsize=(20, 10), facecolor=BG)
fig.canvas.manager.set_window_title("METALYZER  |  ESP32-S3 Induction Pulse Analyzer")

# Leave space at the bottom for the sliders.
gs = gridspec.GridSpec(
    2, 2,
    figure=fig,
    width_ratios=[1.1, 1],
    height_ratios=[1, 1],
    left=0.04, right=0.97,
    top=0.93, bottom=0.22,
    wspace=0.10, hspace=0.38
)

ax_phase = fig.add_subplot(gs[:, 0])
ax_time  = fig.add_subplot(gs[0, 1])
ax_fft   = fig.add_subplot(gs[1, 1])

# Zoom panel under the main grid.
ax_zoom = fig.add_axes([0.55, 0.07, 0.42, 0.11], facecolor=PANEL)

# Sliders
ax_sl_start  = fig.add_axes([0.55, 0.035, 0.42, 0.015], facecolor='#0a1820')
ax_sl_window = fig.add_axes([0.55, 0.010, 0.42, 0.015], facecolor='#0a1820')

sl_start = Slider(
    ax_sl_start, 'Start',
    0, NUM_SAMPLES - 10,
    valinit=zoom_start,
    valstep=1,
    color=CYAN
)
sl_window = Slider(
    ax_sl_window, 'Window',
    10, NUM_SAMPLES,
    valinit=zoom_window,
    valstep=1,
    color=ORANGE
)

# Slider styling.
for sl in [sl_start, sl_window]:
    sl.label.set_color(TXT)
    sl.label.set_fontsize(7)
    sl.label.set_fontfamily('monospace')
    sl.valtext.set_color(TXT)
    sl.valtext.set_fontsize(7)
    sl.valtext.set_fontfamily('monospace')

def on_slider_change(_val):
    # Sliders change only the zoom window, not the captured data.
    global zoom_start, zoom_window
    zoom_start  = int(sl_start.val)
    zoom_window = int(sl_window.val)

sl_start.on_changed(on_slider_change)
sl_window.on_changed(on_slider_change)

# Header
fig.text(0.5, 0.968,
         "METALYZER  |  INDUCTION PULSE ANALYZER",
         ha='center', va='center',
         fontsize=12, fontweight='bold', fontfamily='monospace',
         color=CYAN,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='#001520',
                   edgecolor=BORDER, lw=1.2))

fig.text(0.01, 0.968, f"FS={SAMPLE_RATE/1e3:.0f} kHz   N={NUM_SAMPLES}",
         ha='left', va='center', fontsize=8, color=DIMTXT, fontfamily='monospace')
fig.text(0.99, 0.968, "ESP32-S3  |  2 Mbaud",
         ha='right', va='center', fontsize=8, color=DIMTXT, fontfamily='monospace')

# Zoom label
fig.text(0.55, 0.185, "ZOOM - signal tail",
         ha='left', va='bottom', fontsize=8,
         color=ORANGE, fontfamily='monospace')

# Axis styling
def style(ax, title, xl='', yl=''):
    # Shared visual style across dashboard panels.
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=CYAN, fontsize=9, fontfamily='monospace',
                 pad=7, loc='left')
    ax.set_xlabel(xl, color=TXT, fontsize=7.5, fontfamily='monospace')
    ax.set_ylabel(yl, color=TXT, fontsize=7.5, fontfamily='monospace')
    ax.tick_params(colors=TXT, labelsize=7)
    ax.grid(color=GRID, linestyle='--', linewidth=0.6, alpha=0.9)
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
        sp.set_linewidth(1.2)

# I/Q phase plot
style(ax_phase, "I/Q PHASE TRACE  (Complex Plane)", "I  [Re]", "Q  [Im]")
ax_phase.set_xlim(-2100, 2100)
ax_phase.set_ylim(-2100, 2100)
ax_phase.axhline(0, color=BORDER, lw=0.8)
ax_phase.axvline(0, color=BORDER, lw=0.8)

for r in [500, 1000, 1500, 2000]:
    c = plt.Circle((0, 0), r, color=DIMTXT, fill=False, lw=0.5, ls='--', alpha=0.35)
    ax_phase.add_patch(c)

line_phase,      = ax_phase.plot([], [], color=CYAN,    lw=0.9, alpha=0.6)
line_phase_dot,  = ax_phase.plot([], [], 'o', color='white', ms=5, zorder=6)

phase_info = ax_phase.text(
    0.02, 0.03, "", transform=ax_phase.transAxes,
    fontsize=8, fontfamily='monospace', color=TXT, va='bottom', linespacing=1.7)

# Time-domain signal
style(ax_time, "TIME SIGNAL  (Pulse Decay)",
      f"samples  [fs={SAMPLE_RATE/1e3:.0f} kHz]", "ADC  [LSB]")
ax_time.set_xlim(0, NUM_SAMPLES)
ax_time.set_ylim(0, 4096)

line_time, = ax_time.plot([], [], color=GREEN, lw=1.1, alpha=0.92)
line_dc,   = ax_time.plot([], [], color=GOLD,  lw=0.8, ls=':', alpha=0.55)

# Vertical markers show the selected zoom window.
zoom_lo = ax_time.axvline(zoom_start,               color=ORANGE, lw=1.0, ls='--', alpha=0.7)
zoom_hi = ax_time.axvline(zoom_start + zoom_window, color=ORANGE, lw=1.0, ls='--', alpha=0.7)

time_info = ax_time.text(
    0.98, 0.95, "", transform=ax_time.transAxes,
    fontsize=8, fontfamily='monospace', color=GOLD, ha='right', va='top')

# FFT spectrum
style(ax_fft, "SPECTRAL ANALYSIS  (FFT)",
      "frequency  [Hz]", "magnitude")
ax_fft.set_xlim(0, SAMPLE_RATE / 2)
ax_fft.set_ylim(0, 160_000)
ax_fft.xaxis.set_major_formatter(EngFormatter(unit='Hz', sep=''))

line_fft,    = ax_fft.plot([], [], color=PINK, lw=1.3, alpha=0.92)
peak_dot,    = ax_fft.plot([], [], 'o', color=GOLD, ms=7, zorder=5)
peak_vline   = ax_fft.axvline(0, color=GOLD, lw=0.9, ls='--', alpha=0.55)

fft_info = ax_fft.text(
    0.98, 0.95, "", transform=ax_fft.transAxes,
    fontsize=8, fontfamily='monospace', color=PINK, ha='right', va='top',
    linespacing=1.7)

# Zoom panel styling
for sp in ax_zoom.spines.values():
    sp.set_edgecolor(ORANGE)
    sp.set_linewidth(1.2)
ax_zoom.tick_params(colors=TXT, labelsize=6.5)
ax_zoom.grid(color=GRID, linestyle='--', linewidth=0.5, alpha=0.8)

line_zoom, = ax_zoom.plot([], [], color=ORANGE, lw=1.4, alpha=0.95)
zoom_info  = ax_zoom.text(
    0.99, 0.92, "", transform=ax_zoom.transAxes,
    fontsize=7, fontfamily='monospace', color=ORANGE, ha='right', va='top')

# Animation
# `t_arr` is the time axis for one capture and is used for complex demodulation.
t_arr = np.arange(NUM_SAMPLES) / SAMPLE_RATE

ALL = [line_phase, line_phase_dot,
       line_time, line_dc, zoom_lo, zoom_hi,
       line_fft, peak_dot, peak_vline,
       line_zoom,
       phase_info, time_info, fft_info, zoom_info]

def update(_frame):
    with data_lock:
        if latest_data is None:
            return ALL
        podatki = latest_data.copy()

    # Estimate the DC component first, then remove it for spectral analysis.
    dc  = np.mean(podatki)
    sig = podatki - dc

    # FFT shows where the main response sits in the frequency domain.
    fft_mag  = np.abs(np.fft.rfft(sig))
    freqs    = np.fft.rfftfreq(NUM_SAMPLES, 1 / SAMPLE_RATE)
    pi       = int(np.argmax(fft_mag[4:])) + 4
    pf       = freqs[pi]
    pm       = fft_mag[pi]

    half  = pm / np.sqrt(2)
    l_idx = np.where(fft_mag[:pi] < half)[0]
    r_idx = np.where(fft_mag[pi:] < half)[0]
    if len(l_idx) and len(r_idx):
        # Estimated Q factor uses the -3 dB bandwidth around the dominant peak.
        bw = freqs[pi + r_idx[0]] - freqs[l_idx[-1]]
        Q  = f"{pf / bw:.1f}" if bw > 0 else "-"
    else:
        Q = "-"

    # Complex demodulation converts the waveform into an I/Q phase trace.
    ref    = np.exp(-1j * 2 * np.pi * pf * t_arr)
    demod  = sig * ref
    r_mean = np.mean(np.abs(demod))

    # Slider-controlled zoom window into the signal tail.
    zs = int(np.clip(zoom_start,  0, NUM_SAMPLES - 2))
    zw = int(np.clip(zoom_window, 2, NUM_SAMPLES - zs))
    ze = min(zs + zw, NUM_SAMPLES)

    zoom_slice = podatki[zs:ze]
    zoom_x     = np.arange(zs, ze)

    # Update artists.
    line_phase.set_data(demod.real, demod.imag)
    line_phase_dot.set_data([demod.real[-1]], [demod.imag[-1]])
    phase_info.set_text(
        f"r_mean = {r_mean:.0f}\n"
        f"f  = {pf/1e3:.2f} kHz\n"
        f"dc = {dc:.0f} LSB")

    line_time.set_data(range(NUM_SAMPLES), podatki)
    line_dc.set_data([0, NUM_SAMPLES - 1], [dc, dc])
    time_info.set_text(f"dc = {dc:.0f} LSB\npeak = {np.max(podatki):.0f} LSB")

    # Update orange marker lines on the time-domain plot.
    zoom_lo.set_xdata([zs, zs])
    zoom_hi.set_xdata([ze, ze])

    line_fft.set_data(freqs, fft_mag)
    peak_dot.set_data([pf], [pm])
    peak_vline.set_xdata([pf, pf])
    fft_info.set_text(
        f"peak  {pf/1e3:.2f} kHz\n"
        f"mag   {pm:.0f}\n"
        f"Q  =  {Q}")

    # Zoom panel.
    if len(zoom_slice) > 0:
        line_zoom.set_data(zoom_x, zoom_slice)
        ax_zoom.set_xlim(zs, ze)
        ymin = float(np.min(zoom_slice))
        ymax = float(np.max(zoom_slice))
        margin = max((ymax - ymin) * 0.1, 5)
        ax_zoom.set_ylim(ymin - margin, ymax + margin)
        zoom_info.set_text(
            f"samples {zs}-{ze}   "
            f"delta={ymax-ymin:.0f} LSB   "
            f"mean={np.mean(zoom_slice):.0f}")

    return ALL

ani = animation.FuncAnimation(
    fig, update,
    interval=35,
    blit=True,
    cache_frame_data=False
)

plt.show()
