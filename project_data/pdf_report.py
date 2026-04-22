from __future__ import annotations

import argparse
import json
import shutil
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


SCRIPT_DIR = Path(__file__).resolve().parent
REPORTS_DIR = SCRIPT_DIR / "reports"

DEFAULT_PRIMARY_FILENAME = "model_report.pdf"

PREPROCESS_DESCRIPTIONS = {
    "raw_v1": (
        "Uporabljen je kontrolni preprocessing brez baseline odstevanja in brez "
        "normalizacije. Model dobi enokanalni surov ADC signal dolzine "
        "{num_samples}, zato ta varianta sluzi kot referencna osnova za oceno, "
        "koliko dejansko prispeva predobdelava signala."
    ),
    "raw_div4095_v1": (
        "Uporabljen je kontrolni preprocessing brez baseline odstevanja in brez "
        "lokalne peak ali RMS normalizacije. Signal se samo deli z ADC referenco "
        "4095, zato model dobi enokanalni vhod dolzine {num_samples} v stabilnejsem "
        "numericnem obsegu, priblizno 0..1."
    ),
    "norm_v1": (
        "Signalu se najprej odsteje baseline, izracunan kot povprecje prvih "
        "{baseline_samples} vzorcev. Nato se signal normalizira z najvecjo "
        "absolutno amplitudo v oknu od vzorca {norm_start} do {norm_end}. "
        "Model zato dobi enokanalni normiran signal dolzine {num_samples}."
    ),
    "rms_v1": (
        "Signalu se najprej odsteje baseline iz prvih {baseline_samples} "
        "vzorcev. Nato se celoten signal deli z RMS energijo, zato model vidi "
        "enokanalni signal dolzine {num_samples}, normiran glede na skupno energijo."
    ),
    "two_channel_v1": (
        "Vhod ima dva kanala. Prvi kanal uporabi baseline odstevanje in peak-window "
        "normalizacijo v oknu {norm_start}-{norm_end}. Drugi kanal uporabi enako "
        "centriran signal, deljen z ADC referenco. Model zato vidi dva komplementarna "
        "pogleda iste meritve."
    ),
    "two_channel_norm_rms_v1": (
        "Vhod ima dva kanala. Prvi kanal uporabi baseline odstevanje in peak-window "
        "normalizacijo v oknu {norm_start}-{norm_end}, drugi kanal pa baseline "
        "odstevanje in RMS normalizacijo. Model zato hkrati dobi lokalno amplitudno "
        "in globalno energijsko normalizirano predstavitev."
    ),
}


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="SectionTitle",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#16324F"),
            spaceBefore=10,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodySmall",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="MonoSmall",
            parent=styles["BodyText"],
            fontName="Courier",
            fontSize=8.5,
            leading=10,
            spaceAfter=4,
        )
    )
    return styles


def _fmt_float(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def _fmt_int(value) -> str:
    if value is None:
        return "-"
    return str(int(value))


def _fmt_size_bytes(value) -> str:
    if value is None:
        return "-"
    size = int(value)
    return f"{size} B ({size / 1024.0:.1f} KiB)"


def _normalize_eval_block(metrics: dict, evaluation_key: str | None) -> dict:
    if evaluation_key:
        if evaluation_key not in metrics:
            raise KeyError(f"Evaluation block '{evaluation_key}' not found in metrics.")
        block = metrics[evaluation_key]
    elif "classification_report" in metrics and "confusion_matrix" in metrics:
        block = metrics
    elif "uint8_tflite_model" in metrics:
        block = metrics["uint8_tflite_model"]
    else:
        raise KeyError("Could not infer evaluation block from metrics payload.")

    if "classification_report" not in block or "confusion_matrix" not in block:
        raise KeyError("Evaluation block does not contain classification_report/confusion_matrix.")

    return block


def _resolve_preprocess_config(metrics: dict, preprocess_config: dict | None) -> dict:
    if preprocess_config:
        return preprocess_config
    if isinstance(metrics.get("preprocess_config"), dict):
        return metrics["preprocess_config"]

    return {
        "preprocess_name": metrics.get("preprocess_name", "unknown"),
        "num_samples": metrics.get("num_samples"),
        "input_channels": (metrics.get("input_shape") or [None, None])[-1],
        "input_mode": "single_channel" if (metrics.get("input_shape") or [None, 1])[-1] == 1 else "two_channel",
        "baseline_samples": None,
        "norm_start": None,
        "norm_end": None,
    }


def _resolve_deployment_info(metrics: dict) -> dict:
    deployment = {}

    if isinstance(metrics.get("deployment"), dict):
        deployment = metrics["deployment"]
        export_mode = deployment.get("export_mode", "keras_float32")
    elif isinstance(metrics.get("quantization"), dict):
        deployment = metrics["quantization"]
        export_mode = deployment.get("export_mode", "uint8_tflite")
    elif isinstance(metrics.get("export"), dict):
        deployment = metrics["export"]
        export_mode = deployment.get("export_mode", "float32_tflite")
    else:
        deployment = {}
        export_mode = None

    input_dtype = deployment.get("input_dtype")
    output_dtype = deployment.get("output_dtype")
    runtime_io_mode = deployment.get("runtime_io_mode")
    if runtime_io_mode is None and (input_dtype or output_dtype):
        runtime_io_mode = f"{input_dtype or '-'} -> {output_dtype or '-'}"

    model_size_bytes = deployment.get("tflite_model_size_bytes")
    if model_size_bytes is None:
        model_size_bytes = deployment.get("model_size_bytes")
    if model_size_bytes is None:
        artifacts = metrics.get("artifacts", {})
        tflite_path = artifacts.get("tflite_model_path")
        if tflite_path:
            try:
                model_size_bytes = Path(tflite_path).stat().st_size
            except OSError:
                model_size_bytes = None
    if model_size_bytes is None:
        artifacts = metrics.get("artifacts", {})
        keras_path = artifacts.get("keras_model_path")
        if keras_path:
            try:
                model_size_bytes = Path(keras_path).stat().st_size
            except OSError:
                model_size_bytes = None

    runtime_target = deployment.get("runtime_target")
    if runtime_target is None:
        if export_mode == "keras_float32":
            runtime_target = "PC / Keras"
        elif export_mode in {"uint8_tflite", "float32_tflite", "float16_tflite"}:
            runtime_target = "ESP32 / TFLite"
        else:
            runtime_target = "-"

    return {
        "export_mode": export_mode,
        "runtime_target": runtime_target,
        "runtime_io_mode": runtime_io_mode,
        "model_size_bytes": model_size_bytes,
    }


def _preprocess_text(preprocess_config: dict) -> str:
    name = str(preprocess_config.get("preprocess_name", "unknown")).strip()
    template = PREPROCESS_DESCRIPTIONS.get(
        name,
        (
            "Uporabljen je preprocessing '{preprocess_name}' z vhodom dolzine {num_samples} "
            "in {input_channels} kanalom/kanali. Podrobna logika ni posebej opisana v "
            "generatorju porocila, zato je treba za podrobnosti pogledati preprocess.py."
        ),
    )
    return template.format(
        preprocess_name=name,
        num_samples=preprocess_config.get("num_samples", "-"),
        input_channels=preprocess_config.get("input_channels", "-"),
        baseline_samples=preprocess_config.get("baseline_samples", "-"),
        norm_start=preprocess_config.get("norm_start", "-"),
        norm_end=preprocess_config.get("norm_end", "-"),
    )


def _metric_explanations() -> list[list[str]]:
    return [
        ["Accuracy", "Delez vseh pravilno klasificiranih vzorcev v testnem sklopu."],
        ["Precision", "Koliko napovedi za razred je bilo pravilnih."],
        ["Recall", "Koliksen delez pravih primerov razreda je model nasel."],
        ["F1-score", "Harmonicna sredina precision in recall; uporaben kompromis med obema."],
        ["Support", "Stevilo testnih vzorcev, ki dejansko pripadajo razredu."],
        ["Macro avg", "Povprecje po razredih, kjer imajo vsi razredi enako tezo."],
        ["Weighted avg", "Povprecje po razredih, utezeno s support, zato bolj sledi velikosti razredov."],
    ]


def _build_summary_rows(metrics: dict, eval_block: dict, preprocess_config: dict, variant_label: str) -> list[list[str]]:
    split = metrics.get("split", {})
    grouping = metrics.get("grouping", {})
    deployment = _resolve_deployment_info(metrics)
    input_shape = metrics.get("input_shape", [])
    if isinstance(input_shape, list):
        input_shape_text = " x ".join(str(v) for v in input_shape)
    else:
        input_shape_text = str(input_shape)

    return [
        ["Run name", str(metrics.get("run_name", "-"))],
        ["Variant", variant_label],
        ["Created", str(metrics.get("created_at", "-"))],
        ["Model type", str(metrics.get("model_type", "-"))],
        ["Preprocess", str(preprocess_config.get("preprocess_name", metrics.get("preprocess_name", "-")))],
        ["Input shape", input_shape_text or "-"],
        ["Input mode", str(preprocess_config.get("input_mode", "-"))],
        ["Input channels", _fmt_int(preprocess_config.get("input_channels"))],
        ["Runtime target", str(deployment.get("runtime_target") or "-")],
        ["Deployment mode", str(deployment.get("export_mode") or "-")],
        ["Tensor I/O", str(deployment.get("runtime_io_mode") or "-")],
        ["Model size", _fmt_size_bytes(deployment.get("model_size_bytes"))],
        ["Total samples", _fmt_int(metrics.get("total_samples"))],
        ["Train / Val / Test", f"{_fmt_int(split.get('train_samples'))} / {_fmt_int(split.get('val_samples'))} / {_fmt_int(split.get('test_samples'))}"],
        ["Total groups", _fmt_int(grouping.get("total_groups"))],
        ["Test accuracy", _fmt_float(eval_block.get("test_accuracy", metrics.get("test_accuracy")))],
    ]


def _build_score_rows(classification_report: dict) -> list[list[str]]:
    rows = [["Razred", "Precision", "Recall", "F1-score", "Support"]]
    reserved = {"accuracy", "macro avg", "weighted avg"}

    class_names = [name for name in classification_report.keys() if name not in reserved]
    for class_name in class_names:
        values = classification_report[class_name]
        rows.append(
            [
                str(class_name),
                _fmt_float(values.get("precision")),
                _fmt_float(values.get("recall")),
                _fmt_float(values.get("f1-score")),
                _fmt_int(values.get("support")),
            ]
        )

    for aggregate_name in ("macro avg", "weighted avg"):
        values = classification_report.get(aggregate_name, {})
        rows.append(
            [
                aggregate_name,
                _fmt_float(values.get("precision")),
                _fmt_float(values.get("recall")),
                _fmt_float(values.get("f1-score")),
                _fmt_int(values.get("support")),
            ]
        )

    accuracy = classification_report.get("accuracy")
    support = classification_report.get("weighted avg", {}).get("support")
    rows.append(["accuracy", _fmt_float(accuracy), "-", "-", _fmt_int(support)])
    return rows


def _make_table(data: list[list[str]], col_widths=None, header: bool = True) -> Table:
    table = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEADING", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D8E6F3")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#102A43")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9FB3C8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#F6F9FC")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if not header:
        style = [
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("LEADING", (0, 0), (-1, -1), 10),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9FB3C8")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.whitesmoke, colors.HexColor("#F6F9FC")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
    table.setStyle(TableStyle(style))
    return table


def _build_confusion_figure(labels: list[str], cm: np.ndarray, cm_norm: np.ndarray | None) -> BytesIO:
    fig, ax = plt.subplots(figsize=(7.3, 5.4))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Napovedan razred")
    ax.set_ylabel("Pravi razred")
    ax.set_title("Konfuzijska matrika")

    threshold = (float(np.max(cm)) / 2.0) if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = str(int(cm[i, j]))
            if cm_norm is not None:
                text = f"{int(cm[i, j])}\n{cm_norm[i, j]:.2f}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=8,
            )

    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return buffer


def _first_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#486581"))
    canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 1.2 * cm, f"Stran {doc.page}")
    canvas.restoreState()


def generate_pdf_report(
    *,
    metrics: dict,
    output_path: Path,
    preprocess_config: dict | None = None,
    evaluation_key: str | None = None,
    variant_label: str | None = None,
    title: str | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = _styles()
    eval_block = _normalize_eval_block(metrics, evaluation_key)
    preprocess_config = _resolve_preprocess_config(metrics, preprocess_config)
    labels = [str(label) for label in metrics.get("labels", [])]
    if not labels:
        labels = [
            str(key)
            for key in eval_block["classification_report"].keys()
            if key not in {"accuracy", "macro avg", "weighted avg"}
        ]

    conf_matrix = np.asarray(eval_block["confusion_matrix"], dtype=np.float32)
    conf_matrix_norm = None
    if eval_block.get("confusion_matrix_normalized") is not None:
        conf_matrix_norm = np.asarray(eval_block["confusion_matrix_normalized"], dtype=np.float32)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.6 * cm,
    )

    report_title = title or f"Validacija modela {metrics.get('run_name', '')}".strip()
    variant_text = variant_label or "Model"

    story = [
        Paragraph(report_title, styles["Title"]),
        Paragraph(
            f"Porocilo za run <b>{metrics.get('run_name', '-')}</b> "
            f"({variant_text.lower()}).",
            styles["BodyText"],
        ),
        Spacer(1, 0.25 * cm),
        Paragraph("Povzetek modela in podatkov", styles["SectionTitle"]),
        _make_table(
            _build_summary_rows(metrics, eval_block, preprocess_config, variant_text),
            col_widths=[4.8 * cm, 11.0 * cm],
            header=False,
        ),
        Spacer(1, 0.25 * cm),
        Paragraph("Metoda predprocesiranja", styles["SectionTitle"]),
        Paragraph(_preprocess_text(preprocess_config), styles["BodySmall"]),
        Paragraph(
            (
                f"Uporabljen vhod ima dolzino <b>{_fmt_int(preprocess_config.get('num_samples'))}</b> "
                f"vzorcev in <b>{_fmt_int(preprocess_config.get('input_channels'))}</b> kanal/kanala. "
                f"Delitev podatkov je uporabljala strategijo <b>{metrics.get('split', {}).get('split_strategy', '-')}</b>."
            ),
            styles["BodySmall"],
        ),
        Spacer(1, 0.2 * cm),
        Paragraph("Pomen metrik", styles["SectionTitle"]),
        _make_table(
            [["Metrika", "Pomen"], *_metric_explanations()],
            col_widths=[3.3 * cm, 12.5 * cm],
            header=True,
        ),
        Spacer(1, 0.2 * cm),
        Paragraph("Skupni rezultat", styles["SectionTitle"]),
        _make_table(
            [
                ["Metric", "Vrednost"],
                ["Accuracy", _fmt_float(eval_block.get("test_accuracy", metrics.get("test_accuracy")))],
                ["Macro precision", _fmt_float(eval_block["classification_report"].get("macro avg", {}).get("precision"))],
                ["Macro recall", _fmt_float(eval_block["classification_report"].get("macro avg", {}).get("recall"))],
                ["Macro F1-score", _fmt_float(eval_block["classification_report"].get("macro avg", {}).get("f1-score"))],
                ["Weighted F1-score", _fmt_float(eval_block["classification_report"].get("weighted avg", {}).get("f1-score"))],
            ],
            col_widths=[5.5 * cm, 4.2 * cm],
            header=True,
        ),
        PageBreak(),
        Paragraph("Rezultati po razredih", styles["SectionTitle"]),
        _make_table(
            _build_score_rows(eval_block["classification_report"]),
            col_widths=[4.0 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm],
            header=True,
        ),
        Spacer(1, 0.35 * cm),
        Paragraph("Konfuzijska matrika", styles["SectionTitle"]),
        Paragraph(
            "V vsaki celici je prikazano stevilo primerov, spodnja vrednost pa predstavlja normaliziran delez znotraj pravega razreda.",
            styles["BodySmall"],
        ),
        Image(
            _build_confusion_figure(labels, conf_matrix, conf_matrix_norm),
            width=16.2 * cm,
            height=11.6 * cm,
        ),
    ]

    doc.build(story, onFirstPage=_first_page, onLaterPages=_first_page)
    return output_path


def generate_and_copy_report(
    *,
    metrics: dict,
    run_dir: Path,
    shared_reports_dir: Path,
    preprocess_config: dict | None = None,
    evaluation_key: str | None = None,
    variant_label: str | None = None,
    title: str | None = None,
    filename: str = DEFAULT_PRIMARY_FILENAME,
) -> dict[str, str]:
    run_dir = Path(run_dir)
    shared_reports_dir = Path(shared_reports_dir)

    primary_path = generate_pdf_report(
        metrics=metrics,
        output_path=run_dir / filename,
        preprocess_config=preprocess_config,
        evaluation_key=evaluation_key,
        variant_label=variant_label,
        title=title,
    )

    shared_reports_dir.mkdir(parents=True, exist_ok=True)
    shared_path = shared_reports_dir / f"{metrics.get('run_name', run_dir.name)}_report.pdf"
    if primary_path.resolve() != shared_path.resolve():
        shutil.copy2(primary_path, shared_path)

    return {
        "model_report_path": str(primary_path.resolve()),
        "shared_report_path": str(shared_path.resolve()),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a PDF report from saved METALYZER metrics.")
    parser.add_argument("--metrics", required=True, help="Path to model_metrics.json.")
    parser.add_argument("--preprocess", default=None, help="Optional path to preprocess_config.json.")
    parser.add_argument("--output", default=None, help="Optional output PDF path.")
    parser.add_argument(
        "--evaluation-key",
        default=None,
        help="Optional nested evaluation block, e.g. uint8_tflite_model.",
    )
    parser.add_argument("--variant-label", default=None, help="Visible label for the evaluated model variant.")
    parser.add_argument("--title", default=None, help="Optional custom report title.")
    return parser.parse_args()


def main():
    args = _parse_args()
    metrics_path = Path(args.metrics)
    metrics = load_json(metrics_path)
    preprocess_config = load_json(Path(args.preprocess)) if args.preprocess else None
    output_path = Path(args.output) if args.output else metrics_path.with_suffix(".pdf")

    generated = generate_pdf_report(
        metrics=metrics,
        output_path=output_path,
        preprocess_config=preprocess_config,
        evaluation_key=args.evaluation_key,
        variant_label=args.variant_label,
        title=args.title,
    )
    print(generated.resolve())


if __name__ == "__main__":
    main()
