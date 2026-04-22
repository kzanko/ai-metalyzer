import os
import csv
import queue
import threading
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

try:
    import serial
    from serial.tools import list_ports
except Exception:
    serial = None
    list_ports = None

try:
    import matplotlib
    matplotlib.use('TkAgg')
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
except Exception:
    matplotlib = None
    FigureCanvasTkAgg = None
    Figure = None

APP_NAME = "Metalyzer Dataset Manager"
APP_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = APP_DIR / "project_data"
DEFAULT_NUM_SAMPLES = 800
DEFAULT_BAUD = 2_000_000
# Keep this marker aligned with the ESP32 firmware packet header.
SERIAL_MARKER = b"CAS:"

# Metadata columns describe each capture; signal samples `t0 ... t799` are
# appended after these fields.
META_COLUMNS = [
    "timestamp",
    "label",
    "sample_id",
    "object_desc",
    "angle",
    "distance",
    "note",
    "take_id",
    "decay_index",
    "sample_rate_hz",
]


def ensure_dirs(root: Path):
    """Create the base folders used by the capture and ML pipeline."""
    for sub in ["raw", "merged", "processed", "models", "reports"]:
        (root / sub).mkdir(parents=True, exist_ok=True)


class ESP32Reader:
    """Read one complete ESP32 serial packet as a 1D signal plus sample rate."""
    def __init__(self, port: str, baud: int, num_samples: int):
        self.port = port
        self.baud = baud
        self.num_samples = num_samples
        self.ser = None
        self.buffer = bytearray()
        # Each 16-bit ADC sample uses two bytes.
        self.need = num_samples * 2
        # Extra buffer headroom handles serial data arriving in chunks.
        self.max_buf = self.need * 4 + 256

    def open(self):
        if serial is None:
            raise RuntimeError("pyserial is not installed")
        self.ser = serial.Serial(self.port, self.baud, timeout=0.05)
        try:
            self.ser.setDTR(False)
            self.ser.setRTS(False)
        except Exception:
            pass

    def close(self):
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None

    def read_decay(self):
        if self.ser is None:
            raise RuntimeError("Serijski port ni odprt")

        while True:
            # Pull all queued driver bytes at once when possible.
            waiting = self.ser.in_waiting
            if waiting > 0:
                self.buffer += self.ser.read(waiting)
            else:
                chunk = self.ser.read(1)
                if chunk:
                    self.buffer += chunk

            if len(self.buffer) > self.max_buf:
                # Keep the newest valid marker and drop stale data before it.
                pos = self.buffer.rfind(SERIAL_MARKER)
                self.buffer = self.buffer[pos:] if pos != -1 else self.buffer[-self.max_buf:]

            # The newest marker is most likely the latest complete packet.
            pos = self.buffer.rfind(SERIAL_MARKER)
            if pos == -1:
                continue

            tail = self.buffer[pos + len(SERIAL_MARKER):]
            nl = tail.find(b'\n')
            if nl == -1:
                continue

            cas_line = tail[:nl].decode('ascii', errors='ignore').strip()
            payload = tail[nl + 1:]
            if len(payload) < self.need:
                continue

            raw = payload[:self.need]
            arr = np.frombuffer(raw, dtype='<u2').astype(np.float32)
            try:
                fs = float(cas_line)
            except Exception:
                # Keep the signal usable even if the sampling rate cannot be parsed.
                fs = np.nan

            consumed = pos + len(SERIAL_MARKER) + nl + 1 + self.need
            self.buffer = self.buffer[consumed:]
            return arr, fs


class App(tk.Tk):
    """Desktop GUI for capture, CSV merging, and basic preprocessing."""
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1280x860")

        self.root_dir = tk.StringVar(value=str(DEFAULT_ROOT))
        self.port_var = tk.StringVar()
        self.baud_var = tk.StringVar(value=str(DEFAULT_BAUD))
        self.num_samples_var = tk.StringVar(value=str(DEFAULT_NUM_SAMPLES))
        self.label_var = tk.StringVar(value="iron")
        self.sample_id_var = tk.StringVar(value="01")
        self.object_desc_var = tk.StringVar(value="")
        self.angle_var = tk.StringVar(value="")
        self.distance_var = tk.StringVar(value="")
        self.note_var = tk.StringVar(value="")
        self.capture_count_var = tk.StringVar(value="20")
        self.take_id_var = tk.StringVar(value="001")
        self.status_var = tk.StringVar(value="Ready")
        self.preview_queue = queue.Queue()
        self.capture_thread = None
        self.stop_flag = False
        self.latest_signal = None
        self.latest_fs = None

        # Create folders on startup so capture can begin immediately.
        ensure_dirs(self._get_root_dir())
        self._build_ui()
        self._refresh_ports()
        # Poll preview data from the worker thread without blocking tkinter.
        self.after(100, self._poll_preview)

    @staticmethod
    def _increment_numeric_string(value: str, default_width: int = 3):
        # Preserve width for tidy names such as 001 -> 002 -> 003.
        text = value.strip()
        if not text:
            return str(1).zfill(default_width)
        if not re.fullmatch(r"\d+", text):
            return text
        width = max(len(text), default_width)
        return str(int(text) + 1).zfill(width)

    def _get_root_dir(self) -> Path:
        # Resolve relative paths from the project root.
        text = self.root_dir.get().strip()
        root = Path(text).expanduser() if text else DEFAULT_ROOT
        if not root.is_absolute():
            root = APP_DIR / root
        return root.resolve()

    def _build_ui(self):
        # Main layout: settings row plus three pipeline tabs.
        top = ttk.Frame(self)
        top.pack(fill="x", padx=10, pady=8)

        ttk.Label(top, text="Project root:").pack(side="left")
        ttk.Entry(top, textvariable=self.root_dir, width=70).pack(side="left", padx=6)
        ttk.Button(top, text="Browse", command=self._choose_root).pack(side="left")
        ttk.Button(top, text="Refresh COM", command=self._refresh_ports).pack(side="left", padx=8)

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab_capture = ttk.Frame(notebook)
        self.tab_merge = ttk.Frame(notebook)
        self.tab_pre = ttk.Frame(notebook)
        notebook.add(self.tab_capture, text="Capture")
        notebook.add(self.tab_merge, text="Merge")
        notebook.add(self.tab_pre, text="Preprocess")

        self._build_capture_tab()
        self._build_merge_tab()
        self._build_preprocess_tab()

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Label(bottom, textvariable=self.status_var).pack(side="left")

    def _choose_root(self):
        d = filedialog.askdirectory(initialdir=str(self._get_root_dir()))
        if d:
            root = Path(d).expanduser().resolve()
            self.root_dir.set(str(root))
            ensure_dirs(root)

    def _refresh_ports(self):
        # COM ports are detected dynamically, so no fixed port is hardcoded.
        ports = []
        if list_ports is not None:
            ports = [p.device for p in list_ports.comports()]
        self.port_combo["values"] = ports
        if ports and not self.port_var.get():
            self.port_var.set(ports[0])

    def _build_capture_tab(self):
        # Left panel: capture parameters. Right panel: latest live waveform.
        left = ttk.Frame(self.tab_capture)
        left.pack(side="left", fill="y", padx=(10, 6), pady=10)
        right = ttk.Frame(self.tab_capture)
        right.pack(side="left", fill="both", expand=True, padx=(6, 10), pady=10)

        form = [
            ("COM port", self.port_var),
            ("Baud", self.baud_var),
            ("Num samples", self.num_samples_var),
            ("Metal label", self.label_var),
            ("Sample ID", self.sample_id_var),
            ("Object desc", self.object_desc_var),
            ("Angle", self.angle_var),
            ("Distance", self.distance_var),
            ("Note", self.note_var),
            ("Take ID", self.take_id_var),
            ("Capture decays", self.capture_count_var),
        ]
        self.port_combo = ttk.Combobox(left, textvariable=self.port_var, width=18, state="readonly")
        row = 0
        for label, var in form:
            ttk.Label(left, text=label).grid(row=row, column=0, sticky="w", pady=4)
            if label == "COM port":
                self.port_combo.grid(row=row, column=1, sticky="ew", pady=4)
            else:
                ttk.Entry(left, textvariable=var, width=24).grid(row=row, column=1, sticky="ew", pady=4)
            row += 1

        ttk.Button(left, text="Capture batch", command=self._start_capture).grid(row=row, column=0, columnspan=2, sticky="ew", pady=(12, 4))
        ttk.Button(left, text="Stop", command=self._stop_capture).grid(row=row+1, column=0, columnspan=2, sticky="ew", pady=4)

        if Figure is not None:
            fig = Figure(figsize=(8, 5), dpi=100)
            self.ax = fig.add_subplot(111)
            self.ax.set_title("Live decay preview")
            self.ax.set_xlabel("Sample index")
            self.ax.set_ylabel("ADC")
            self.line, = self.ax.plot([], [])
            self.canvas = FigureCanvasTkAgg(fig, master=right)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
        else:
            ttk.Label(right, text="Matplotlib is not available.").pack()

    def _build_merge_tab(self):
        # Use this when one experiment has multiple separate CSV files.
        top = ttk.Frame(self.tab_merge)
        top.pack(fill="x", padx=10, pady=10)
        ttk.Button(top, text="Choose CSV files", command=self._choose_merge_files).pack(side="left")
        ttk.Button(top, text="Merge selected", command=self._merge_selected).pack(side="left", padx=6)
        ttk.Label(top, text="Output name").pack(side="left", padx=(16, 4))
        self.merge_name_var = tk.StringVar(value="metals_raw_v1")
        ttk.Entry(top, textvariable=self.merge_name_var, width=28).pack(side="left")

        self.merge_list = tk.Listbox(self.tab_merge, selectmode=tk.EXTENDED)
        self.merge_list.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.merge_files = []

    def _build_preprocess_tab(self):
        # Quickly test simple signal preparation variants before training.
        # Note: this step writes to `processed`, while the training script reads
        # `project_data/merged` by default. Keep that aligned for experiments.
        top = ttk.Frame(self.tab_pre)
        top.pack(fill="x", padx=10, pady=10)
        self.pre_file_var = tk.StringVar(value="")
        ttk.Button(top, text="Load merged CSV", command=self._choose_pre_file).pack(side="left")
        ttk.Entry(top, textvariable=self.pre_file_var, width=60).pack(side="left", padx=6)
        ttk.Label(top, text="Method").pack(side="left", padx=(12, 4))
        # Add new preprocessing methods both here and in `_run_preprocess()`.
        self.pre_method_var = tk.StringVar(value="baseline_maxnorm")
        ttk.Combobox(top, textvariable=self.pre_method_var, state="readonly", width=22,
                     values=["none", "baseline", "baseline_maxnorm", "baseline_zscore"]).pack(side="left")
        ttk.Label(top, text="Baseline samples").pack(side="left", padx=(12, 4))
        self.base_n_var = tk.StringVar(value="50")
        ttk.Entry(top, textvariable=self.base_n_var, width=8).pack(side="left")
        ttk.Label(top, text="Output name").pack(side="left", padx=(12, 4))
        self.pre_out_var = tk.StringVar(value="metals_baseline_maxnorm_v1")
        ttk.Entry(top, textvariable=self.pre_out_var, width=28).pack(side="left")
        ttk.Button(top, text="Run preprocess", command=self._run_preprocess).pack(side="left", padx=6)

        self.pre_text = tk.Text(self.tab_pre, height=30)
        self.pre_text.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def _start_capture(self):
        if self.capture_thread and self.capture_thread.is_alive():
            messagebox.showwarning(APP_NAME, "Capture is already running.")
            return
        self.stop_flag = False
        # Capture runs in a worker thread so tkinter stays responsive.
        self.capture_thread = threading.Thread(target=self._capture_worker, daemon=True)
        self.capture_thread.start()

    def _stop_capture(self):
        self.stop_flag = True
        self.status_var.set("Stopping capture ...")

    def _capture_worker(self):
        reader = None
        try:
            # Read GUI parameters once at the start of a capture batch.
            port = self.port_var.get().strip()
            baud = int(self.baud_var.get())
            num_samples = int(self.num_samples_var.get())
            n_decays = int(self.capture_count_var.get())
            label = self.label_var.get().strip()
            sample_id = self.sample_id_var.get().strip()
            take_id = self.take_id_var.get().strip()
            object_desc = self.object_desc_var.get().strip()
            angle = self.angle_var.get().strip()
            distance = self.distance_var.get().strip()
            note = self.note_var.get().strip()
            if not port or not label:
                raise ValueError("COM port and metal label are required")

            reader = ESP32Reader(port, baud, num_samples)
            reader.open()
            self.status_var.set(f"Capture running: {label}, sample {sample_id}, take {take_id}")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = self._get_root_dir() / "raw" / label
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{label}_sample{sample_id}_take{take_id}_{timestamp}.csv"

            # Each row is one decay waveform from the same capture session.
            sample_cols = [f"t{i}" for i in range(num_samples)]
            captured_count = 0
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(META_COLUMNS + sample_cols)
                for idx in range(n_decays):
                    if self.stop_flag:
                        break
                    arr, fs = reader.read_decay()
                    # Send preview data through a queue instead of drawing from the worker thread.
                    self.preview_queue.put((arr.copy(), fs))
                    row = [
                        datetime.now().isoformat(timespec="seconds"),
                        label,
                        sample_id,
                        object_desc,
                        angle,
                        distance,
                        note,
                        take_id,
                        idx,
                        fs,
                    ] + arr.astype(np.int32).tolist()
                    writer.writerow(row)
                    captured_count += 1

            # Prepare the next take id after a successful capture batch.
            next_take_id = self._increment_numeric_string(take_id) if captured_count > 0 else take_id
            self.after(0, self._finish_capture_success, out_path, next_take_id, captured_count)
        except Exception as e:
            self.after(0, self._finish_capture_error, str(e))
        finally:
            if reader is not None:
                reader.close()

    def _finish_capture_success(self, out_path: Path, next_take_id: str, captured_count: int):
        self.take_id_var.set(next_take_id)
        self.status_var.set(
            f"Saved {captured_count} decays: {out_path} | next Take ID: {next_take_id}"
        )

    def _finish_capture_error(self, error_message: str):
        self.status_var.set(f"Error: {error_message}")
        messagebox.showerror(APP_NAME, error_message)

    def _poll_preview(self):
        try:
            while True:
                arr, fs = self.preview_queue.get_nowait()
                self.latest_signal = arr
                self.latest_fs = fs
                if Figure is not None:
                    # Dynamic Y range keeps small signal changes visible.
                    self.line.set_data(np.arange(len(arr)), arr)
                    self.ax.set_xlim(0, len(arr))
                    y0, y1 = float(np.min(arr)), float(np.max(arr))
                    if y0 == y1:
                        y1 = y0 + 1
                    margin = max((y1 - y0) * 0.1, 5)
                    self.ax.set_ylim(y0 - margin, y1 + margin)
                    title = f"Live decay preview | fs={fs:.0f} Hz" if not np.isnan(fs) else "Live decay preview"
                    self.ax.set_title(title)
                    self.canvas.draw_idle()
        except queue.Empty:
            pass
        self.after(100, self._poll_preview)

    def _choose_merge_files(self):
        files = filedialog.askopenfilenames(
            filetypes=[("CSV", "*.csv")],
            initialdir=str(self._get_root_dir() / "raw"),
        )
        if not files:
            return
        self.merge_files = list(files)
        self.merge_list.delete(0, tk.END)
        for f in self.merge_files:
            self.merge_list.insert(tk.END, f)

    def _merge_selected(self):
        selection = self.merge_list.curselection()
        if not selection:
            messagebox.showwarning(APP_NAME, "Choose files to merge.")
            return
        files = [self.merge_files[i] for i in selection]
        dfs = []
        for f in files:
            # Assumption: all selected files use the same column schema.
            dfs.append(pd.read_csv(f))
        merged = pd.concat(dfs, ignore_index=True)
        out = self._get_root_dir() / "merged" / f"{self.merge_name_var.get().strip()}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(out, index=False)
        self.status_var.set(f"Merge saved: {out}")
        messagebox.showinfo(APP_NAME, f"Merge complete:\n{out}\nRows: {len(merged)}")

    def _choose_pre_file(self):
        f = filedialog.askopenfilename(
            filetypes=[("CSV", "*.csv")],
            initialdir=str(self._get_root_dir() / "merged"),
        )
        if f:
            self.pre_file_var.set(f)

    def _run_preprocess(self):
        f = self.pre_file_var.get().strip()
        if not f:
            messagebox.showwarning(APP_NAME, "Load a merged CSV first.")
            return
        method = self.pre_method_var.get().strip()
        base_n = int(self.base_n_var.get())
        df = pd.read_csv(f)
        sample_cols = [c for c in df.columns if c.startswith("t")]
        X = df[sample_cols].to_numpy(dtype=np.float32)

        # Process each waveform independently by row.
        if method == "none":
            Xp = X.copy()
        elif method == "baseline":
            # Subtract the baseline estimated from the beginning of the waveform.
            baseline = np.mean(X[:, :base_n], axis=1, keepdims=True)
            Xp = X - baseline
        elif method == "baseline_maxnorm":
            # Normalize each baseline-corrected waveform by its own peak.
            baseline = np.mean(X[:, :base_n], axis=1, keepdims=True)
            Xc = X - baseline
            denom = np.max(np.abs(Xc), axis=1, keepdims=True)
            denom[denom < 1e-8] = 1.0
            Xp = Xc / denom
        elif method == "baseline_zscore":
            # Z-score emphasizes shape instead of absolute amplitude.
            baseline = np.mean(X[:, :base_n], axis=1, keepdims=True)
            Xc = X - baseline
            mu = np.mean(Xc, axis=1, keepdims=True)
            sd = np.std(Xc, axis=1, keepdims=True)
            sd[sd < 1e-8] = 1.0
            Xp = (Xc - mu) / sd
        else:
            raise ValueError("Unknown preprocessing method")

        out_df = df.copy()
        out_df[sample_cols] = Xp
        out = self._get_root_dir() / "processed" / f"{self.pre_out_var.get().strip()}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out, index=False)

        # Short GUI output acts as a mini report for the preprocessing step.
        self.pre_text.delete("1.0", tk.END)
        self.pre_text.insert(tk.END, f"Input: {f}\n")
        self.pre_text.insert(tk.END, f"Method: {method}\n")
        self.pre_text.insert(tk.END, f"Rows: {len(out_df)}\n")
        self.pre_text.insert(tk.END, f"Samples per decay: {len(sample_cols)}\n")
        self.pre_text.insert(tk.END, f"Output: {out}\n")
        self.status_var.set(f"Preprocess saved: {out}")
        messagebox.showinfo(APP_NAME, f"Preprocess complete:\n{out}")


if __name__ == "__main__":
    # Standalone desktop program for preparing training data.
    app = App()
    app.mainloop()
