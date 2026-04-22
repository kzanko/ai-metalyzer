# Project Data

This folder contains the Python scripts and model artifacts used by the
METALYZER training and deployment workflow.

The raw capture CSV files, merged training datasets, processed datasets, and
generated reports are intentionally not tracked in Git. They are created locally
by the capture GUI and training scripts:

- `raw/` stores per-session capture CSV files.
- `merged/` stores combined datasets used by training.
- `processed/` stores optional preprocessed CSV exports.
- `reports/` stores generated comparison reports.
- `models/` stores trained Keras models, TensorFlow Lite exports, generated
  firmware headers, metrics, and training-history plots.

To create a new dataset, flash the acquisition firmware, then run:

```bash
python src/metalyzer_dataset_manager.py
```

To train a model from merged CSV files:

```bash
python project_data/train_metal_model.py
```
