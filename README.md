# METALYZER - ESP32-S3 Metal Classification Prototype

METALYZER is a pulse-induction metal detector prototype that captures the decay
response of a search coil and classifies the target material with a small 1D CNN.
The project combines ESP32-S3 firmware, Python data tools, trained model
artifacts, and an optional embedded TensorFlow Lite Micro inference build.

![Hardware prototype](docs/images/hardware.jpg)

## Highlights

- ESP32-S3-DevKitC-1 firmware built with PlatformIO and Arduino.
- ADS7883 12-bit SPI ADC sampled at a target rate of 937.5 kHz.
- 800-sample pulse-decay capture streamed as binary serial packets.
- Python live plotter, dataset capture GUI, preprocessing, training, and live
  inference dashboard.
- CNN models for five classes: `Air`, `Al`, `Cu`, `Fe`, and `cumix` (copper
  alloy).
- Generated firmware headers for running the selected model on the ESP32-S3.

## Hardware

| Function | Part / value |
| --- | --- |
| Controller | ESP32-S3-DevKitC-1 |
| ADC | ADS7883, 12-bit, SPI |
| Search coil | 150 uH air-core coil |
| Resonant capacitor | 22 nF |
| Approx. resonance | 87.6 kHz from 150 uH and 22 nF |
| Pulse switch | N-channel MOSFET, low-side drive |
| Protection | BAT54S Schottky diodes |
| Amplifier | OPA365 |
| Output filter | 20 ohm + 330 pF |
| Display | 128 x 64 I2C OLED at address `0x3C` |

| Signal | ESP32-S3 GPIO |
| --- | ---: |
| MOSFET gate / pulse output | 5 |
| ADS7883 CS | 10 |
| ADS7883 CLK | 12 |
| ADS7883 MISO | 13 |
| OLED SDA | 1 |
| OLED SCL | 2 |

![Circuit schematic](docs/images/circuit-schematic.png)

![3D enclosure model](docs/images/enclosure-3d-model.png)

## Software

The default firmware mode is raw acquisition. It emits:

```text
CAS:<measured_sample_rate>\n
[800 x uint16_t little-endian]
```

The Python tools use the same packet protocol for plotting, dataset collection,
and live inference.

| Tool | Path | Purpose |
| --- | --- | --- |
| Acquisition firmware | `src/main.cpp` | Captures and streams raw 12-bit decay signals. |
| Embedded inference firmware | `src/embedded.cpp` | Runs capture, preprocessing, display, and model inference on ESP32-S3. |
| Shared signal pipeline | `include/metalyzer_signal_pipeline.h` | Keeps firmware capture and preprocessing logic aligned. |
| Live plotter | `src/plotter.py` | Displays time signal, FFT, I/Q phase trace, and zoomed tail. |
| Dataset GUI | `src/metalyzer_dataset_manager.py` | Captures labeled CSV files, merges datasets, and previews preprocessing. |
| Live AI inference | `project_data/live_metal_inference.py` | Runs trained Keras inference from live ESP32 packets. |
| Training script | `project_data/train_metal_model.py` | Trains and evaluates the 1D CNN models. |
| Model export scripts | `project_data/prepare_float32_model_for_esp32.py`, `project_data/quantize_existing_model_for_esp32.py` | Export models for ESP32 firmware. |

![Live signal dashboard](docs/images/live-dashboard.png)

![Dataset manager](docs/images/dataset-manager.png)

## Current Model

The active embedded model is selected in
`include/generated/metal_model_selection.h`.

Current selected run:

```text
esp32_cnn_small_two_channel_norm_rms_v1_float32
```

This model uses a two-channel preprocessing input:

- channel 1: baseline subtraction + peak-window normalization
- channel 2: baseline subtraction + RMS normalization

The retained metrics show:

| Model | Input | Test accuracy | Macro F1 | Best validation accuracy |
| --- | --- | ---: | ---: | ---: |
| `cnn_small_raw_v1` | raw ADC signal | 79.4% | 0.797 | 83.0% |
| `cnn_small_two_channel_norm_rms_v1` | normalized + RMS channels | 75.7% | 0.758 | 83.5% |

The raw model achieved the stronger offline score, while the two-channel model
is the selected embedded candidate because its preprocessing is more robust to
small capture differences.

![Aluminum signal response](docs/images/aluminum-signal-response.png)

![Iron signal response](docs/images/iron-signal-response.png)

## Build Firmware

Install PlatformIO, then run the default acquisition firmware build from the
repository root:

```bash
pio run -e esp32-s3-devkitc-1
```

Upload to the board:

```bash
pio run -e esp32-s3-devkitc-1 -t upload
```

Open the serial monitor:

```bash
pio device monitor -b 115200
```

Raw acquisition is enabled in the default environment:

```ini
[env:esp32-s3-devkitc-1]
```

Build the embedded AI inference firmware with the second environment:

```bash
pio run -e esp32-s3-devkitc-1-embedded
```

## Run Python Tools

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Set the serial port manually if auto-detection cannot identify the ESP32-S3:

```powershell
$env:METALYZER_PORT = "COM9"
```

Run the live signal plotter:

```bash
python src/plotter.py
```

Run the dataset manager:

```bash
python src/metalyzer_dataset_manager.py
```

Run live AI inference from the selected Keras model:

```bash
python project_data/live_metal_inference.py
```

## Dataset Workflow

Raw and merged CSV datasets are not tracked in Git. Use the dataset manager to
capture labeled batches into `project_data/raw/`, merge them into
`project_data/merged/`, then train with:

```bash
python project_data/train_metal_model.py
```

Generated reports are written to `project_data/reports/`. Trained model
artifacts are written to `project_data/models/`.

## Repository Layout

```text
.
|-- docs/images/                 Hardware, schematic, and software screenshots
|-- include/                     Shared firmware headers and model selector
|-- lib/                         PlatformIO local libraries
|-- project_data/                Python ML pipeline and model artifacts
|-- src/                         ESP32 firmware and desktop Python tools
|-- test/                        PlatformIO test folder
|-- platformio.ini               PlatformIO build configuration
|-- requirements.txt             Python dependencies
`-- README.md
```

## License

No open-source license has been selected yet. Add a license before publishing if
you want others to reuse the code.
