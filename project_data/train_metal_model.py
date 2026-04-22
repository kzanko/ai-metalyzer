"""
Train METALYZER models with modular preprocessing, experiment folders, and
traceable validation splits.

Before running:
pip install pandas numpy scikit-learn matplotlib tensorflow reportlab
"""

from __future__ import annotations

import json
import platform
import re
from datetime import datetime
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from pdf_report import generate_and_copy_report
from preprocess import get_preprocessor, get_preprocess_metadata


# =========================
# SETTINGS
# =========================
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "merged"
REPORTS_DIR = SCRIPT_DIR / "reports"

MODEL_TYPE = "cnn_small"
PREPROCESS_NAME = "two_channel_norm_rms_v1"
NUM_SAMPLES = 800

BASE_MODELS_DIR = SCRIPT_DIR / "models"
RUN_NAME = f"{MODEL_TYPE}_{PREPROCESS_NAME}"
OUTPUT_DIR = BASE_MODELS_DIR / RUN_NAME

RANDOM_SEED = 42
EPOCHS = 40
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 8
TRAIN_DTYPE = "float32"
SHIFT_AUG_MAX = 0

# Grouping uses capture-session metadata. If `sample_id` was not changed
# between captures, a time gap separates distinct capture sessions.
DEFAULT_OUTER_SPLITS = 7
MIN_GROUP_SPLITS = 5
SESSION_GAP_SECONDS = 60


# =========================
# CSV LOADING
# =========================
def infer_label_from_filename(path: Path) -> str:
    """Example: `Cu_1000_samples.csv` -> `Cu`."""
    stem = path.stem
    return stem.split("_")[0]


def detect_label_column(df: pd.DataFrame) -> str | None:
    """Find common class-label column names."""
    candidates = ["label", "metal", "class", "target"]
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def detect_sample_columns(df: pd.DataFrame) -> list[str]:
    """Find and sort signal columns `t0 ... t799`."""
    sample_cols = []

    for col in df.columns:
        col_str = str(col).strip().lower()
        if re.fullmatch(r"t\d+", col_str):
            sample_cols.append(col)

    if len(sample_cols) != NUM_SAMPLES:
        raise ValueError(
            f"Found {len(sample_cols)} sample columns t0..t799, expected {NUM_SAMPLES}."
        )

    return sorted(sample_cols, key=lambda value: int(str(value)[1:]))


def load_one_csv(path: Path) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load one CSV file and return:
    - signal samples
    - labels
    - metadata for grouped validation and documentation
    """
    # `low_memory=False` avoids chunk-based dtype inference, which is cleaner
    # for mixed metadata columns in experiment logs.
    df = pd.read_csv(path, low_memory=False)

    print(f"\n=== FILE: {path.name} ===")
    print("HEAD:")
    print(df.head())
    print("\nCOLUMNS:")
    print(list(df.columns))
    print("\nDTYPES:")
    print(df.dtypes)

    dup_count = int(df.duplicated().sum())
    null_count = int(df.isnull().sum().sum())
    print(f"\nDUPLICATES: {dup_count}")
    print(f"NULLS TOTAL: {null_count}")

    label_col = detect_label_column(df)
    sample_cols = detect_sample_columns(df)

    if null_count > 0:
        df = df.dropna(subset=sample_cols)
        print(f"Rows after dropna: {len(df)}")

    X = df[sample_cols].to_numpy(dtype=np.float32)

    if label_col is not None:
        y = df[label_col].astype(str).to_numpy()
    else:
        inferred = infer_label_from_filename(path)
        y = np.array([inferred] * len(df), dtype=str)

    metadata = df[[col for col in df.columns if col not in sample_cols]].copy()
    metadata["resolved_label"] = y
    metadata["source_csv"] = path.name

    return X, y, metadata


def load_dataset(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, list[str]]:
    """Read all CSV files from `merged/` and combine them into one dataset."""
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {data_dir.resolve()}")

    X_parts = []
    y_parts = []
    meta_parts = []

    for csv_path in csv_files:
        X_i, y_i, meta_i = load_one_csv(csv_path)
        X_parts.append(X_i)
        y_parts.append(y_i)
        meta_parts.append(meta_i)

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    metadata = pd.concat(meta_parts, ignore_index=True)

    print("\n=== DATASET SUMMARY ===")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    labels, counts = np.unique(y, return_counts=True)
    for label, count in zip(labels, counts):
        print(f"  {label:>12s}: {count}")

    return X, y, metadata, [path.name for path in csv_files]


# =========================
# GROUPING AND SPLIT
# =========================
def _stringify_meta(value) -> str:
    """Convert a metadata value into a stable part of a group key."""
    if pd.isna(value):
        return "<empty>"
    text = str(value).strip()
    return text if text else "<empty>"


def build_capture_groups(metadata: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """
    Build group IDs for grouped validation.

    Strategy:
    - use capture-level metadata shared by one capture session
    - do not let `decay_index` or the raw `timestamp` define the group, because
      that would split one batch session into individual rows
    - when identical metadata appears again later, split it into a new session
      using the configured time gap
    """
    candidate_cols = [
        col
        for col in ["resolved_label", "take_id", "sample_id", "object_desc", "angle", "distance", "note"]
        if col in metadata.columns
    ]

    if not candidate_cols:
        groups = np.array([f"row_{idx:08d}" for idx in range(len(metadata))], dtype=object)
        return groups, {
            "group_strategy": "row_level_fallback",
            "group_columns": [],
            "session_gap_seconds": None,
            "total_groups": int(len(groups)),
        }

    if "timestamp" in metadata.columns:
        timestamps = pd.to_datetime(metadata["timestamp"], errors="coerce")
    else:
        timestamps = pd.Series(pd.NaT, index=metadata.index, dtype="datetime64[ns]")
    base_keys = metadata[candidate_cols].apply(
        lambda row: "|".join(f"{col}={_stringify_meta(row[col])}" for col in candidate_cols),
        axis=1,
    )

    groups = pd.Series(index=metadata.index, dtype="object")

    for base_key, row_indices in base_keys.groupby(base_keys).groups.items():
        idx_list = list(row_indices)
        subset_ts = timestamps.loc[idx_list]

        if subset_ts.notna().any():
            ordered_idx = subset_ts.sort_values(kind="mergesort").index.tolist()
            session_idx = 0
            prev_ts = None

            for row_idx in ordered_idx:
                ts = timestamps.loc[row_idx]
                if pd.notna(ts) and prev_ts is not None:
                    if (ts - prev_ts).total_seconds() > SESSION_GAP_SECONDS:
                        session_idx += 1
                groups.loc[row_idx] = f"{base_key}|session={session_idx:03d}"
                if pd.notna(ts):
                    prev_ts = ts
        else:
            for row_idx in idx_list:
                groups.loc[row_idx] = f"{base_key}|session=000"

    groups_array = groups.to_numpy(dtype=object)
    return groups_array, {
        "group_strategy": "metadata_session_group",
        "group_columns": candidate_cols,
        "session_gap_seconds": SESSION_GAP_SECONDS,
        "total_groups": int(pd.Series(groups_array).nunique()),
    }


def _class_group_counts(y: np.ndarray, groups: np.ndarray) -> dict:
    df = pd.DataFrame({"label": y, "group": groups})
    series = df.drop_duplicates().groupby("label")["group"].nunique().sort_index()
    return {str(label): int(count) for label, count in series.items()}


def stratified_group_split(y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Create a train/val/test split that:
    - keeps classes approximately balanced
    - keeps the same capture group out of multiple splits

    Falls back to a row-level stratified split when there are not enough groups.
    """
    group_counts_per_class = _class_group_counts(y, groups)
    min_groups_per_class = min(group_counts_per_class.values()) if group_counts_per_class else 0

    if min_groups_per_class >= MIN_GROUP_SPLITS:
        outer_splits = min(DEFAULT_OUTER_SPLITS, min_groups_per_class)
        inner_splits = outer_splits - 1

        outer = StratifiedGroupKFold(
            n_splits=outer_splits,
            shuffle=True,
            random_state=RANDOM_SEED,
        )
        dummy_outer = np.zeros((len(y), 1), dtype=np.int8)
        train_val_idx, test_idx = next(outer.split(dummy_outer, y, groups))

        y_train_val = y[train_val_idx]
        groups_train_val = groups[train_val_idx]

        inner = StratifiedGroupKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=RANDOM_SEED + 1,
        )
        dummy_inner = np.zeros((len(y_train_val), 1), dtype=np.int8)
        train_rel, val_rel = next(inner.split(dummy_inner, y_train_val, groups_train_val))

        train_idx = train_val_idx[train_rel]
        val_idx = train_val_idx[val_rel]

        split_info = {
            "split_strategy": "stratified_group_kfold",
            "outer_splits": int(outer_splits),
            "inner_splits": int(inner_splits),
            "min_groups_per_class": int(min_groups_per_class),
            "group_counts_per_class": group_counts_per_class,
        }
        return train_idx, val_idx, test_idx, split_info

    # Useful for tiny datasets, but not as methodologically strict as grouped splitting.
    all_indices = np.arange(len(y))
    train_idx, temp_idx, y_train, y_temp = train_test_split(
        all_indices,
        y,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=y_temp,
    )

    split_info = {
        "split_strategy": "row_level_stratified_fallback",
        "outer_splits": None,
        "inner_splits": None,
        "min_groups_per_class": int(min_groups_per_class),
        "group_counts_per_class": group_counts_per_class,
    }
    return train_idx, val_idx, test_idx, split_info


def distribution_from_indices(y: np.ndarray, indices: np.ndarray, label_names: list[str]) -> dict:
    """Return `{label: count}` for a selected split."""
    subset = y[indices]
    return {label: int(np.sum(subset == label)) for label in label_names}


def group_distribution_from_indices(y: np.ndarray, groups: np.ndarray, indices: np.ndarray) -> dict:
    """Return the number of unique groups per class for a selected split."""
    df = pd.DataFrame({"label": y[indices], "group": groups[indices]})
    series = df.drop_duplicates().groupby("label")["group"].nunique().sort_index()
    return {str(label): int(count) for label, count in series.items()}


# =========================
# PREPROCESSING SETUP
# =========================
def apply_preprocessing(X_raw: np.ndarray, preprocess_name: str, num_samples: int) -> tuple[np.ndarray, dict]:
    """
    Apply the selected preprocessing to all signals and prepare the Conv1D tensor.

    Rules:
    - if preprocessing returns `(800,)`, the input becomes `(N, 800, 1)`
    - if preprocessing returns `(800, 2)`, it stays `(N, 800, 2)`
    """
    preprocessor = get_preprocessor(preprocess_name, num_samples=num_samples)
    preprocess_meta = get_preprocess_metadata(preprocess_name, num_samples=num_samples)

    processed_rows = [preprocessor(row) for row in X_raw]
    X_proc = np.stack(processed_rows, axis=0).astype(np.float32)

    if X_proc.ndim == 2:
        X_proc = X_proc[..., np.newaxis]
    elif X_proc.ndim != 3:
        raise ValueError(f"Unsupported shape after preprocessing: {X_proc.shape}")

    return X_proc, preprocess_meta


def augment_with_temporal_shifts(X: np.ndarray, y: np.ndarray, max_shift: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Augment the training split with small temporal shifts so the model is less
    sensitive to one- or two-sample timing differences between capture modes.
    """
    if max_shift <= 0:
        return X, y

    augmented_X = [X]
    augmented_y = [y]

    for shift in range(1, max_shift + 1):
        shifted_left = np.empty_like(X)
        shifted_left[:, :-shift, :] = X[:, shift:, :]
        shifted_left[:, -shift:, :] = X[:, -1:, :]
        augmented_X.append(shifted_left)
        augmented_y.append(y)

        shifted_right = np.empty_like(X)
        shifted_right[:, shift:, :] = X[:, :-shift, :]
        shifted_right[:, :shift, :] = X[:, :1, :]
        augmented_X.append(shifted_right)
        augmented_y.append(y)

    return np.concatenate(augmented_X, axis=0), np.concatenate(augmented_y, axis=0)


# =========================
# MODELS
# =========================
def build_cnn_small(input_shape: tuple[int, int], num_classes: int) -> tf.keras.Model:
    """Baseline 1D CNN model."""
    inputs = tf.keras.Input(shape=input_shape, dtype=tf.float32)

    x = tf.keras.layers.Conv1D(16, kernel_size=7, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    x = tf.keras.layers.Conv1D(32, kernel_size=5, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    x = tf.keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)

    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="cnn_small")


def build_cnn_tiny(input_shape: tuple[int, int], num_classes: int) -> tf.keras.Model:
    """Smaller and faster 1D CNN for lightweight experiments."""
    inputs = tf.keras.Input(shape=input_shape, dtype=tf.float32)

    x = tf.keras.layers.Conv1D(8, kernel_size=7, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    x = tf.keras.layers.Conv1D(16, kernel_size=5, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    x = tf.keras.layers.Conv1D(24, kernel_size=3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)

    x = tf.keras.layers.Dense(24, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="cnn_tiny")


def build_model(model_type: str, input_shape: tuple[int, int], num_classes: int) -> tf.keras.Model:
    """Select and build the requested model."""
    model_type = str(model_type).strip().lower()

    if model_type == "cnn_small":
        model = build_cnn_small(input_shape=input_shape, num_classes=num_classes)
    elif model_type == "cnn_tiny":
        model = build_cnn_tiny(input_shape=input_shape, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported MODEL_TYPE: {model_type}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# =========================
# REPORTING
# =========================
def compute_top_confusions(cm: np.ndarray, labels: list[str]) -> list[dict]:
    """Return the largest class confusions from a confusion matrix."""
    items = []
    for true_idx, true_label in enumerate(labels):
        for pred_idx, pred_label in enumerate(labels):
            if true_idx == pred_idx:
                continue
            count = int(cm[true_idx, pred_idx])
            if count <= 0:
                continue
            items.append({"true": true_label, "pred": pred_label, "count": count})

    items.sort(key=lambda item: item["count"], reverse=True)
    return items


def update_run_summary(summary_row: dict):
    """Update `reports/run_summary.csv` as the central run comparison table."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS_DIR / "run_summary.csv"

    row_df = pd.DataFrame([summary_row])
    if summary_path.exists():
        existing = pd.read_csv(summary_path)
        existing = existing[existing["run_name"] != summary_row["run_name"]]
        combined = pd.concat([existing, row_df], ignore_index=True)
    else:
        combined = row_df

    combined = combined.sort_values(by=["created_at", "run_name"], ascending=[False, True])
    combined.to_csv(summary_path, index=False)


# =========================
# MAIN PIPELINE
# =========================
def main():
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    tf.keras.backend.set_floatx(TRAIN_DTYPE)

    X_raw, y_raw, metadata, data_files = load_dataset(DATA_DIR)
    groups, group_info = build_capture_groups(metadata)

    print("\n=== RUN CONFIG ===")
    print(f"MODEL_TYPE      : {MODEL_TYPE}")
    print(f"PREPROCESS_NAME : {PREPROCESS_NAME}")
    print(f"NUM_SAMPLES     : {NUM_SAMPLES}")
    print(f"TRAIN_DTYPE     : {TRAIN_DTYPE}")
    print(f"OUTPUT_DIR      : {OUTPUT_DIR}")
    print(f"GROUP_STRATEGY  : {group_info['group_strategy']}")
    print(f"TOTAL_GROUPS    : {group_info['total_groups']}")

    print("\n=== PREPROCESSING ===")
    X_proc, preprocess_meta = apply_preprocessing(
        X_raw,
        preprocess_name=PREPROCESS_NAME,
        num_samples=NUM_SAMPLES,
    )
    print(f"Processed shape : {X_proc.shape}")
    print(f"Input mode      : {preprocess_meta['input_mode']}")

    label_names = sorted(np.unique(y_raw))
    label_to_idx = {label: idx for idx, label in enumerate(label_names)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    y = np.array([label_to_idx[value] for value in y_raw], dtype=np.int32)

    train_idx, val_idx, test_idx, split_info = stratified_group_split(y_raw, groups)

    X_train = X_proc[train_idx]
    X_val = X_proc[val_idx]
    X_test = X_proc[test_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    original_train_samples = int(len(X_train))
    X_train, y_train = augment_with_temporal_shifts(X_train, y_train, SHIFT_AUG_MAX)

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"Split strategy : {split_info['split_strategy']}")
    print(f"Shift aug max  : {SHIFT_AUG_MAX}")

    input_shape = tuple(int(dim) for dim in X_train.shape[1:])
    model = build_model(
        model_type=MODEL_TYPE,
        input_shape=input_shape,
        num_classes=len(label_names),
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTEST LOSS: {test_loss:.6f}")
    print(f"TEST ACC : {test_acc:.6f}")

    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    report_text = classification_report(
        y_test,
        y_pred,
        target_names=label_names,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=label_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(y_test, y_pred)
    cm_norm = confusion_matrix(y_test, y_pred, normalize="true")
    top_confusions = compute_top_confusions(cm, label_names)

    print("\n=== CLASSIFICATION REPORT ===")
    print(report_text)

    print("\n=== CONFUSION MATRIX ===")
    print(cm)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = OUTPUT_DIR / "metal_model.keras"
    label_map_path = OUTPUT_DIR / "metal_label_map.json"
    metrics_path = OUTPUT_DIR / "model_metrics.json"
    preprocess_cfg_path = OUTPUT_DIR / "preprocess_config.json"
    history_png = OUTPUT_DIR / "training_history.png"

    model.save(model_path)

    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(idx_to_label, f, ensure_ascii=False, indent=2)

    preprocess_cfg = {
        "preprocess_name": PREPROCESS_NAME,
        "num_samples": NUM_SAMPLES,
        "baseline_samples": preprocess_meta["baseline_samples"],
        "norm_start": preprocess_meta["norm_start"],
        "norm_end": preprocess_meta["norm_end"],
        "input_mode": preprocess_meta["input_mode"],
        "input_channels": preprocess_meta["input_channels"],
        "shift_aug_max": SHIFT_AUG_MAX,
    }
    with open(preprocess_cfg_path, "w", encoding="utf-8") as f:
        json.dump(preprocess_cfg, f, ensure_ascii=False, indent=2)

    epochs_ran = int(len(history.history["accuracy"]))
    best_epoch = int(np.argmax(history.history["val_accuracy"])) + 1
    best_val_accuracy = float(np.max(history.history["val_accuracy"]))
    created_at = datetime.now().isoformat(timespec="seconds")
    model_size_bytes = int(model_path.stat().st_size)

    metrics = {
        "run_name": RUN_NAME,
        "created_at": created_at,
        "model_type": MODEL_TYPE,
        "preprocess_name": PREPROCESS_NAME,
        "data_dir": str(DATA_DIR.resolve()),
        "data_files": data_files,
        "num_classes": len(label_names),
        "num_samples": NUM_SAMPLES,
        "total_samples": int(len(X_proc)),
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
        "input_shape": list(input_shape),
        "labels": label_names,
        "grouping": {
            **group_info,
            "group_counts_per_class": _class_group_counts(y_raw, groups),
        },
        "split": {
            **split_info,
            "random_seed": RANDOM_SEED,
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
            "test_samples": int(len(test_idx)),
            "train_groups": int(pd.Series(groups[train_idx]).nunique()),
            "val_groups": int(pd.Series(groups[val_idx]).nunique()),
            "test_groups": int(pd.Series(groups[test_idx]).nunique()),
            "train_label_distribution": distribution_from_indices(y_raw, train_idx, label_names),
            "val_label_distribution": distribution_from_indices(y_raw, val_idx, label_names),
            "test_label_distribution": distribution_from_indices(y_raw, test_idx, label_names),
            "train_group_distribution": group_distribution_from_indices(y_raw, groups, train_idx),
            "val_group_distribution": group_distribution_from_indices(y_raw, groups, val_idx),
            "test_group_distribution": group_distribution_from_indices(y_raw, groups, test_idx),
        },
        "deployment": {
            "export_mode": "keras_float32",
            "input_dtype": "float32",
            "output_dtype": "float32",
            "runtime_io_mode": "float32->float32",
            "model_size_bytes": model_size_bytes,
            "model_path": str(model_path.resolve()),
        },
        "training_config": {
            "train_dtype": TRAIN_DTYPE,
            "epochs_requested": EPOCHS,
            "epochs_ran": epochs_ran,
            "best_epoch": best_epoch,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "shift_aug_max": SHIFT_AUG_MAX,
            "original_train_samples": original_train_samples,
            "augmented_train_samples": int(len(X_train)),
        },
        "summary": {
            "accuracy": float(test_acc),
            "macro_f1": float(report_dict["macro avg"]["f1-score"]),
            "macro_precision": float(report_dict["macro avg"]["precision"]),
            "macro_recall": float(report_dict["macro avg"]["recall"]),
            "best_val_accuracy": best_val_accuracy,
        },
        "top_confusions": top_confusions,
        "history": {
            "accuracy": [float(v) for v in history.history.get("accuracy", [])],
            "val_accuracy": [float(v) for v in history.history.get("val_accuracy", [])],
            "loss": [float(v) for v in history.history.get("loss", [])],
            "val_loss": [float(v) for v in history.history.get("val_loss", [])],
        },
        "environment": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "keras_floatx": tf.keras.backend.floatx(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "artifacts": {
            "keras_model_path": str(model_path.resolve()),
            "label_map_path": str(label_map_path.resolve()),
            "metrics_path": str(metrics_path.resolve()),
            "preprocess_config_path": str(preprocess_cfg_path.resolve()),
            "training_history_path": str(history_png.resolve()),
        },
    }
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="train_acc")
    plt.plot(history.history["val_accuracy"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Training history | {RUN_NAME}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(history_png, dpi=150)
    plt.close()

    report_paths = generate_and_copy_report(
        metrics=metrics,
        run_dir=OUTPUT_DIR,
        shared_reports_dir=REPORTS_DIR,
        preprocess_config=preprocess_cfg,
        variant_label="Trenirani Keras model",
        title=f"Validacija modela {RUN_NAME}",
    )
    metrics["artifacts"].update(report_paths)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    update_run_summary(
        {
            "created_at": created_at,
            "run_name": RUN_NAME,
            "model_type": MODEL_TYPE,
            "preprocess_name": PREPROCESS_NAME,
            "input_mode": preprocess_meta["input_mode"],
            "input_channels": preprocess_meta["input_channels"],
            "input_shape": "x".join(str(v) for v in input_shape),
            "total_samples": int(len(X_proc)),
            "total_groups": int(group_info["total_groups"]),
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
            "test_samples": int(len(test_idx)),
            "train_groups": int(pd.Series(groups[train_idx]).nunique()),
            "val_groups": int(pd.Series(groups[val_idx]).nunique()),
            "test_groups": int(pd.Series(groups[test_idx]).nunique()),
            "test_accuracy": float(test_acc),
            "macro_f1": float(report_dict["macro avg"]["f1-score"]),
            "macro_precision": float(report_dict["macro avg"]["precision"]),
            "macro_recall": float(report_dict["macro avg"]["recall"]),
            "best_val_accuracy": best_val_accuracy,
            "best_epoch": best_epoch,
            "epochs_ran": epochs_ran,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "train_dtype": TRAIN_DTYPE,
            "shift_aug_max": SHIFT_AUG_MAX,
            "split_strategy": split_info["split_strategy"],
            "group_strategy": group_info["group_strategy"],
        }
    )

    print("\n=== SHRANJENO ===")
    print(model_path.resolve())
    print(label_map_path.resolve())
    print(metrics_path.resolve())
    print(preprocess_cfg_path.resolve())
    print(history_png.resolve())
    print(Path(report_paths["model_report_path"]).resolve())
    print(Path(report_paths["shared_report_path"]).resolve())
    print((REPORTS_DIR / "run_summary.csv").resolve())

    print("\nLabel map:")
    for idx, label in idx_to_label.items():
        print(f"  {idx} -> {label}")


if __name__ == "__main__":
    main()
