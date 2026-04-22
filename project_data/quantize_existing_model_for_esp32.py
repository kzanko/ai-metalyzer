"""
Quantize an existing trained METALYZER run for ESP32.

What this script does:
1. loads an already trained `.keras` model from `project_data/models/<run_name>`
2. rebuilds the dataset with the run's stored preprocessing config
3. exports a full-integer `uint8` TFLite model for ESP32
4. stores the ESP32-ready artifacts back under `project_data/models/<esp32_run_name>`
5. updates `include/generated/` selector headers so `src/embedded.cpp` uses the
   chosen export at build time

Examples:
python project_data/quantize_existing_model_for_esp32.py
python project_data/quantize_existing_model_for_esp32.py --source-run cnn_small_two_channel_norm_rms_v1
python project_data/quantize_existing_model_for_esp32.py --select-only esp32_cnn_small_norm_v1_uint8
python project_data/quantize_existing_model_for_esp32.py --list-runs
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

import train_metal_model as base
from pdf_report import generate_and_copy_report


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODELS_DIR = base.BASE_MODELS_DIR

DEFAULT_SOURCE_RUN = "cnn_small_two_channel_v1"
DEFAULT_SELECT_AFTER_EXPORT = True
DEFAULT_REPRESENTATIVE_DATASET_SIZE = 256

SELECTOR_INCLUDE_DIR = PROJECT_DIR / "include" / "generated"
SELECTION_HEADER_PATH = SELECTOR_INCLUDE_DIR / "metal_model_selection.h"

FIRMWARE_SUBDIR_NAME = "firmware"
MODEL_FILENAME = "metal_model.keras"
TFLITE_FILENAME = "metal_model_uint8.tflite"
LABEL_MAP_FILENAME = "metal_label_map.json"
PREPROCESS_FILENAME = "preprocess_config.json"
METRICS_FILENAME = "model_metrics.json"
QUANT_REPORT_FILENAME = "quantization_report.json"
TRAINING_HISTORY_FILENAME = "training_history.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-run",
        default=DEFAULT_SOURCE_RUN,
        help="Existing trained run inside project_data/models to quantize.",
    )
    parser.add_argument(
        "--output-run",
        default=None,
        help="Output run name inside project_data/models. Default: esp32_<source>_uint8.",
    )
    parser.add_argument(
        "--representative-size",
        type=int,
        default=DEFAULT_REPRESENTATIVE_DATASET_SIZE,
        help="How many training samples to use for TFLite calibration.",
    )
    parser.add_argument(
        "--no-select",
        action="store_true",
        help="Export artifacts but do not switch include/generated to this model.",
    )
    parser.add_argument(
        "--select-only",
        default=None,
        help="Do not quantize. Just point include/generated to an already exported ESP32 run.",
    )
    parser.add_argument(
        "--list-runs",
        action="store_true",
        help="List available source and exported model directories, then exit.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def normalize_output_run_name(source_run_name: str) -> str:
    source_run_name = str(source_run_name).strip()
    if source_run_name.startswith("esp32_") and source_run_name.endswith("_uint8"):
        return source_run_name
    return f"esp32_{source_run_name}_uint8"


def source_artifact_paths(run_dir: Path) -> dict[str, Path]:
    return {
        "model": run_dir / MODEL_FILENAME,
        "label_map": run_dir / LABEL_MAP_FILENAME,
        "preprocess": run_dir / PREPROCESS_FILENAME,
        "metrics": run_dir / METRICS_FILENAME,
        "training_history": run_dir / TRAINING_HISTORY_FILENAME,
    }


def export_artifact_paths(run_dir: Path) -> dict[str, Path]:
    firmware_dir = run_dir / FIRMWARE_SUBDIR_NAME
    return {
        "tflite": run_dir / TFLITE_FILENAME,
        "label_map": run_dir / LABEL_MAP_FILENAME,
        "preprocess": run_dir / PREPROCESS_FILENAME,
        "metrics": run_dir / METRICS_FILENAME,
        "quant_report": run_dir / QUANT_REPORT_FILENAME,
        "training_history": run_dir / TRAINING_HISTORY_FILENAME,
        "firmware_dir": firmware_dir,
        "firmware_model_header": firmware_dir / "metal_model_uint8.h",
        "firmware_config_header": firmware_dir / "metal_model_uint8_config.h",
    }


def is_model_run(run_dir: Path) -> bool:
    paths = source_artifact_paths(run_dir)
    return paths["model"].exists() and paths["label_map"].exists() and paths["preprocess"].exists()


def is_export_run(run_dir: Path) -> bool:
    paths = export_artifact_paths(run_dir)
    return paths["tflite"].exists() and paths["label_map"].exists() and paths["preprocess"].exists()


def list_runs():
    model_runs = []
    export_runs = []
    for run_dir in sorted(MODELS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        if is_model_run(run_dir):
            model_runs.append(run_dir.name)
        if is_export_run(run_dir):
            export_runs.append(run_dir.name)

    print("\nAvailable trained runs:")
    for name in model_runs:
        print(f"  - {name}")

    print("\nAvailable ESP32 exports:")
    for name in export_runs:
        print(f"  - {name}")


def load_labels(label_map_path: Path) -> list[str]:
    label_map = load_json(label_map_path)
    normalized = {int(key): str(value) for key, value in label_map.items()}
    return [normalized[index] for index in sorted(normalized)]


def copy_if_needed(src: Path, dst: Path):
    if not src.exists():
        return
    if src.resolve() == dst.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def make_representative_dataset(x_train: np.ndarray, sample_count: int):
    rng = np.random.default_rng(base.RANDOM_SEED)
    count = min(len(x_train), int(sample_count))
    indices = rng.choice(len(x_train), size=count, replace=False)
    subset = x_train[indices].astype(np.float32, copy=False)

    def generator():
        for row in subset:
            yield [row[np.newaxis, ...]]

    return generator


def convert_to_uint8_tflite(model: tf.keras.Model, x_train: np.ndarray, representative_size: int) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = make_representative_dataset(x_train, representative_size)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    return converter.convert()


def quantize_to_uint8(x: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    q = np.round((x / scale) + float(zero_point))
    return np.clip(q, 0, 255).astype(np.uint8)


def dequantize_output(x_q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    return (x_q.astype(np.float32) - float(zero_point)) * scale


def inspect_tflite_model(tflite_model: bytes) -> dict:
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_scale, input_zero_point = input_details["quantization"]
    output_scale, output_zero_point = output_details["quantization"]

    if input_scale <= 0 or output_scale <= 0:
        raise ValueError("Expected a quantized TFLite model with valid scale metadata.")

    return {
        "input_shape": [int(v) for v in input_details["shape"]],
        "input_dtype": np.dtype(input_details["dtype"]).name,
        "input_scale": float(input_scale),
        "input_zero_point": int(input_zero_point),
        "output_shape": [int(v) for v in output_details["shape"]],
        "output_dtype": np.dtype(output_details["dtype"]).name,
        "output_scale": float(output_scale),
        "output_zero_point": int(output_zero_point),
        "runtime_io_mode": f"{np.dtype(input_details['dtype']).name}->{np.dtype(output_details['dtype']).name}",
    }


def evaluate_uint8_tflite_model(
    tflite_model: bytes,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[float, np.ndarray, dict]:
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_scale, input_zero_point = input_details["quantization"]
    output_scale, output_zero_point = output_details["quantization"]

    if input_scale <= 0 or output_scale <= 0:
        raise ValueError("Expected a quantized TFLite model with valid scale metadata.")
    if input_details["dtype"] != np.uint8 or output_details["dtype"] != np.uint8:
        raise ValueError(
            f"Expected uint8 I/O model, got input={input_details['dtype']}, output={output_details['dtype']}"
        )

    probs = np.zeros((len(x_test), output_details["shape"][-1]), dtype=np.float32)
    preds = np.zeros(len(x_test), dtype=np.int32)

    for idx, sample in enumerate(x_test):
        x_q = quantize_to_uint8(sample, input_scale, input_zero_point)[np.newaxis, ...]
        interpreter.set_tensor(input_details["index"], x_q)
        interpreter.invoke()
        y_q = interpreter.get_tensor(output_details["index"])[0]
        y_prob = dequantize_output(y_q, output_scale, output_zero_point)
        probs[idx] = y_prob
        preds[idx] = int(np.argmax(y_prob))

    accuracy = float(np.mean(preds == y_test))
    quant_info = {
        "input_shape": [int(v) for v in input_details["shape"]],
        "input_dtype": np.dtype(input_details["dtype"]).name,
        "input_scale": float(input_scale),
        "input_zero_point": int(input_zero_point),
        "output_shape": [int(v) for v in output_details["shape"]],
        "output_dtype": np.dtype(output_details["dtype"]).name,
        "output_scale": float(output_scale),
        "output_zero_point": int(output_zero_point),
        "runtime_io_mode": f"{np.dtype(input_details['dtype']).name}->{np.dtype(output_details['dtype']).name}",
    }
    return accuracy, preds, quant_info


def build_eval_block(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    label_ids = list(range(len(labels)))
    report = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=labels,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    cm_norm = confusion_matrix(y_true, y_pred, labels=label_ids, normalize="true")
    return {
        "test_accuracy": float(np.mean(y_pred == y_true)),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
        "top_confusions": base.compute_top_confusions(cm, labels),
    }


def format_c_array(data: bytes, values_per_line: int = 12) -> str:
    hex_values = [f"0x{byte:02X}" for byte in data]
    lines = []
    for start in range(0, len(hex_values), values_per_line):
        lines.append("  " + ", ".join(hex_values[start:start + values_per_line]))
    return ",\n".join(lines)


def format_cpp_float_literal(value: float) -> str:
    text = f"{float(value):.9g}"
    if "e" not in text and "." not in text:
        text += ".0"
    return f"{text}f"


def save_model_header(model_bytes: bytes, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "#pragma once\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n\n"
        f"alignas(16) const unsigned char g_metal_model_uint8[] = {{\n{format_c_array(model_bytes)}\n}};\n"
        f"constexpr size_t g_metal_model_uint8_len = {len(model_bytes)};\n"
    )
    out_path.write_text(content, encoding="utf-8")


def save_model_config_header(
    out_path: Path,
    *,
    run_name: str,
    preprocess_meta: dict,
    quant_info: dict,
    labels: list[str],
    model_size_bytes: int,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels_cpp = ", ".join(json.dumps(label, ensure_ascii=True) for label in labels)
    content = f"""#pragma once
#include <stddef.h>

namespace metalyzer_generated {{

constexpr const char* kRunName = {json.dumps(run_name, ensure_ascii=True)};
constexpr const char* kPreprocessName = {json.dumps(str(preprocess_meta["preprocess_name"]), ensure_ascii=True)};
constexpr size_t kModelInputLength = {int(preprocess_meta["num_samples"])};
constexpr size_t kModelInputChannels = {int(preprocess_meta["input_channels"])};
constexpr size_t kLabelCount = {len(labels)};
constexpr size_t kModelSizeBytes = {int(model_size_bytes)};

constexpr size_t kBaselineSamples = {int(preprocess_meta["baseline_samples"])};
constexpr size_t kNormStart = {int(preprocess_meta["norm_start"])};
constexpr size_t kNormEnd = {int(preprocess_meta["norm_end"])};

constexpr float kInputScale = {format_cpp_float_literal(quant_info["input_scale"])};
constexpr int kInputZeroPoint = {int(quant_info["input_zero_point"])};
constexpr float kOutputScale = {format_cpp_float_literal(quant_info["output_scale"])};
constexpr int kOutputZeroPoint = {int(quant_info["output_zero_point"])};

constexpr const char* kLabelTable[kLabelCount] = {{{labels_cpp}}};

}}  // namespace metalyzer_generated
"""
    out_path.write_text(content, encoding="utf-8")


def write_selector_headers(export_dir: Path):
    export_paths = export_artifact_paths(export_dir)
    for key in ("firmware_model_header", "firmware_config_header"):
        if not export_paths[key].exists():
            raise FileNotFoundError(f"Missing firmware artifact: {export_paths[key].resolve()}")

    rel_model = export_paths["firmware_model_header"].relative_to(PROJECT_DIR).as_posix()
    rel_config = export_paths["firmware_config_header"].relative_to(PROJECT_DIR).as_posix()
    selection_content = (
        "#pragma once\n\n"
        "// Autogenerated by quantize_existing_model_for_esp32.py.\n"
        "// Edit these paths or rerun the script to switch the active embedded model.\n"
        f'#define METALYZER_SELECTED_MODEL_RUN "{export_dir.name}"\n'
        f'#define METALYZER_SELECTED_MODEL_HEADER "../../{rel_model}"\n'
        f'#define METALYZER_SELECTED_MODEL_CONFIG_HEADER "../../{rel_config}"\n\n'
        "#include METALYZER_SELECTED_MODEL_HEADER\n"
        "#include METALYZER_SELECTED_MODEL_CONFIG_HEADER\n"
    )
    SELECTION_HEADER_PATH.parent.mkdir(parents=True, exist_ok=True)
    SELECTION_HEADER_PATH.write_text(selection_content, encoding="utf-8")


def build_dataset_for_run(preprocess_name: str, num_samples: int, labels: list[str]) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        x_raw, y_raw, metadata, data_files = base.load_dataset(base.DATA_DIR)
    groups, group_info = base.build_capture_groups(metadata)
    x_proc, preprocess_meta = base.apply_preprocessing(
        x_raw,
        preprocess_name=preprocess_name,
        num_samples=num_samples,
    )

    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    unknown_labels = sorted({str(value) for value in np.unique(y_raw)} - set(label_to_idx))
    if unknown_labels:
        raise ValueError(
            "Dataset contains labels that are not present in the stored label map: "
            + ", ".join(unknown_labels)
        )

    y = np.array([label_to_idx[str(value)] for value in y_raw], dtype=np.int32)
    train_idx, val_idx, test_idx, split_info = base.stratified_group_split(y_raw, groups)
    label_counts = {label: int(np.sum(y_raw == label)) for label in labels}

    return {
        "x_train": x_proc[train_idx],
        "x_test": x_proc[test_idx],
        "y_test": y[test_idx],
        "data_files": data_files,
        "group_info": group_info,
        "split_info": {
            **split_info,
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
            "test_samples": int(len(test_idx)),
            "train_groups": int(np.unique(groups[train_idx]).size),
            "val_groups": int(np.unique(groups[val_idx]).size),
            "test_groups": int(np.unique(groups[test_idx]).size),
        },
        "preprocess_meta": {
            "preprocess_name": preprocess_name,
            "num_samples": int(num_samples),
            "baseline_samples": int(preprocess_meta["baseline_samples"]),
            "norm_start": int(preprocess_meta["norm_start"]),
            "norm_end": int(preprocess_meta["norm_end"]),
            "input_mode": preprocess_meta["input_mode"],
            "input_channels": int(preprocess_meta["input_channels"]),
        },
        "input_shape": [int(v) for v in x_proc[train_idx].shape[1:]],
        "total_samples": int(len(x_proc)),
        "label_distribution": label_counts,
    }


def ensure_firmware_headers_for_export_run(export_dir: Path, run_name: str | None = None):
    export_paths = export_artifact_paths(export_dir)
    if not export_paths["tflite"].exists():
        raise FileNotFoundError(f"Missing TFLite export: {export_paths['tflite'].resolve()}")
    if not export_paths["label_map"].exists():
        raise FileNotFoundError(f"Missing label map: {export_paths['label_map'].resolve()}")
    if not export_paths["preprocess"].exists():
        raise FileNotFoundError(f"Missing preprocess config: {export_paths['preprocess'].resolve()}")

    model_bytes = export_paths["tflite"].read_bytes()
    quant_info = inspect_tflite_model(model_bytes)
    labels = load_labels(export_paths["label_map"])
    preprocess_meta = load_json(export_paths["preprocess"])

    save_model_header(model_bytes, export_paths["firmware_model_header"])
    save_model_config_header(
        export_paths["firmware_config_header"],
        run_name=run_name or export_dir.name,
        preprocess_meta=preprocess_meta,
        quant_info=quant_info,
        labels=labels,
        model_size_bytes=len(model_bytes),
    )


def main():
    args = parse_args()

    if args.list_runs:
        list_runs()
        return

    if args.select_only:
        export_dir = MODELS_DIR / args.select_only
        if not export_dir.exists():
            raise FileNotFoundError(f"Export run does not exist: {export_dir.resolve()}")
        ensure_firmware_headers_for_export_run(export_dir, run_name=export_dir.name)
        write_selector_headers(export_dir)
        print(f"Selected embedded model: {export_dir.name}")
        print(f"Selector header: {SELECTION_HEADER_PATH.resolve()}")
        return

    source_run = str(args.source_run).strip()
    output_run = str(args.output_run).strip() if args.output_run else normalize_output_run_name(source_run)
    source_dir = MODELS_DIR / source_run
    output_dir = MODELS_DIR / output_run

    if not source_dir.exists():
        raise FileNotFoundError(f"Source run does not exist: {source_dir.resolve()}")

    source_paths = source_artifact_paths(source_dir)
    missing = [str(path.resolve()) for path in source_paths.values() if path.name != TRAINING_HISTORY_FILENAME and not path.exists()]
    if missing:
        raise FileNotFoundError("Missing source artifacts:\n" + "\n".join(missing))

    preprocess_meta = load_json(source_paths["preprocess"])
    preprocess_name = str(preprocess_meta["preprocess_name"]).strip()
    num_samples = int(preprocess_meta["num_samples"])
    labels = load_labels(source_paths["label_map"])

    print("\n=== ESP32 EXPORT CONFIG ===")
    print(f"SOURCE_RUN        : {source_run}")
    print(f"OUTPUT_RUN        : {output_run}")
    print(f"PREPROCESS        : {preprocess_name}")
    print(f"NUM_SAMPLES       : {num_samples}")
    print(f"REPRESENTATIVE_N  : {int(args.representative_size)}")

    dataset = build_dataset_for_run(
        preprocess_name=preprocess_name,
        num_samples=num_samples,
        labels=labels,
    )
    print(f"Total samples     : {dataset['total_samples']}")
    print(f"Label distribution: {dataset['label_distribution']}")
    print(f"Train tensor shape: {dataset['x_train'].shape}")
    print(f"Test tensor shape : {dataset['x_test'].shape}")

    model = tf.keras.models.load_model(source_paths["model"])
    float_probs = model.predict(dataset["x_test"], verbose=0)
    float_preds = np.argmax(float_probs, axis=1).astype(np.int32)
    float_eval = build_eval_block(dataset["y_test"], float_preds, labels)

    tflite_model = convert_to_uint8_tflite(model, dataset["x_train"], int(args.representative_size))
    uint8_accuracy, uint8_preds, quant_info = evaluate_uint8_tflite_model(
        tflite_model,
        dataset["x_test"],
        dataset["y_test"],
    )
    uint8_eval = build_eval_block(dataset["y_test"], uint8_preds, labels)

    print(f"Float accuracy : {float_eval['test_accuracy']:.4f}")
    print(f"UINT8 accuracy : {uint8_accuracy:.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = export_artifact_paths(output_dir)

    copy_if_needed(source_paths["model"], output_dir / MODEL_FILENAME)
    copy_if_needed(source_paths["label_map"], output_paths["label_map"])
    copy_if_needed(source_paths["preprocess"], output_paths["preprocess"])
    copy_if_needed(source_paths["training_history"], output_paths["training_history"])

    output_paths["tflite"].write_bytes(tflite_model)
    save_model_header(tflite_model, output_paths["firmware_model_header"])
    save_model_config_header(
        output_paths["firmware_config_header"],
        run_name=output_run,
        preprocess_meta=preprocess_meta,
        quant_info=quant_info,
        labels=labels,
        model_size_bytes=len(tflite_model),
    )

    source_metrics = load_json(source_paths["metrics"]) if source_paths["metrics"].exists() else {}
    created_at = datetime.now().isoformat(timespec="seconds")

    quant_report = {
        **quant_info,
        "export_mode": "uint8_tflite",
        "source_run_name": source_run,
        "output_run_name": output_run,
        "source_model_dir": str(source_dir.resolve()),
        "output_model_dir": str(output_dir.resolve()),
        "tflite_model_size_bytes": len(tflite_model),
        "keras_test_accuracy": float(float_eval["test_accuracy"]),
        "uint8_tflite_test_accuracy": float(uint8_eval["test_accuracy"]),
        "accuracy_delta": float(uint8_eval["test_accuracy"] - float_eval["test_accuracy"]),
        "firmware_model_header_path": str(output_paths["firmware_model_header"].resolve()),
        "firmware_config_header_path": str(output_paths["firmware_config_header"].resolve()),
        "selector_header_path": str(SELECTION_HEADER_PATH.resolve()),
    }
    save_json(output_paths["quant_report"], quant_report)

    metrics = {
        "run_name": output_run,
        "created_at": created_at,
        "model_type": source_metrics.get("model_type", getattr(model, "name", "keras_model")),
        "preprocess_name": preprocess_name,
        "num_classes": len(labels),
        "num_samples": num_samples,
        "total_samples": dataset["total_samples"],
        "input_shape": dataset["input_shape"],
        "labels": labels,
        "data_dir": str(base.DATA_DIR.resolve()),
        "data_files": dataset["data_files"],
        "source_run_name": source_run,
        "source_model_dir": str(source_dir.resolve()),
        "grouping": dataset["group_info"],
        "split": dataset["split_info"],
        "float_model": float_eval,
        "uint8_tflite_model": uint8_eval,
        "quantization": quant_report,
        "preprocess_config": preprocess_meta,
        "source_model_summary": source_metrics.get("summary", {}),
        "artifacts": {
            "keras_model_path": str((output_dir / MODEL_FILENAME).resolve()),
            "tflite_model_path": str(output_paths["tflite"].resolve()),
            "label_map_path": str(output_paths["label_map"].resolve()),
            "preprocess_config_path": str(output_paths["preprocess"].resolve()),
            "quantization_report_path": str(output_paths["quant_report"].resolve()),
            "firmware_model_header_path": str(output_paths["firmware_model_header"].resolve()),
            "firmware_config_header_path": str(output_paths["firmware_config_header"].resolve()),
        },
    }

    report_paths = generate_and_copy_report(
        metrics=metrics,
        run_dir=output_dir,
        shared_reports_dir=base.REPORTS_DIR,
        preprocess_config=preprocess_meta,
        evaluation_key="uint8_tflite_model",
        variant_label="Kvantiziran ESP32 uint8 TFLite model",
        title=f"Validacija modela {output_run}",
    )
    metrics["artifacts"].update(report_paths)

    save_json(output_paths["metrics"], metrics)

    if not args.no_select and DEFAULT_SELECT_AFTER_EXPORT:
        write_selector_headers(output_dir)
        print(f"Selected embedded model: {output_run}")
        print(f"Selector header      : {SELECTION_HEADER_PATH.resolve()}")
    else:
        print("Selection step skipped.")

    print(f"Exported TFLite      : {output_paths['tflite'].resolve()}")
    print(f"Firmware header dir  : {output_paths['firmware_dir'].resolve()}")
    print(f"Model PDF report     : {report_paths['model_report_path']}")
    print(f"Shared PDF report    : {report_paths['shared_report_path']}")


if __name__ == "__main__":
    main()
