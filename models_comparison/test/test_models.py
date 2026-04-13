"""
test_models.py — Evaluate All Three Fine-tuned Models
======================================================
Runs validation on the test split and reports:
  - mAP50, mAP50-95, Precision, Recall, F1
  - Per-class metrics
  - Inference speed (ms/image)
  - Confusion matrix
  - PR curve

Usage:
    uv run python test_models.py

    # Test a single model only:
    uv run python test_models.py --model yolov8s
    uv run python test_models.py --model yolov11n
    uv run python test_models.py --model rtdetrl
"""

import argparse
import time
from pathlib import Path

import torch
import pandas as pd
from tabulate import tabulate
from ultralytics import YOLO, RTDETR


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML = r"C:\Users\madhu\Downloads\DL_Sem_4_Project\Accident detection model.v2i.yolov8\data.yaml"
IMGSZ     = 640
DEVICE    = 0 if torch.cuda.is_available() else "cpu"
CONF      = 0.25     # confidence threshold for evaluation
IOU       = 0.5      # IoU threshold for NMS

MODELS = {
    "yolov8s":   {
        "weights": "runs/yolov8s/phase2/weights/best.pt",
        "loader":  YOLO,
    },
    "yolov11n":  {
        "weights": "runs/yolov11n/phase2/weights/best.pt",
        "loader":  YOLO,
    },
    "rtdetrl": {
        "weights": "runs/rtdetrl/phase2/weights/best.pt",
        "loader":  RTDETR,
    },
}

OUTPUT_DIR = Path("runs/test_results")


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_model(name: str, cfg: dict) -> dict:
    weights = cfg["weights"]
    loader  = cfg["loader"]

    print(f"\n{'─'*55}")
    print(f" Evaluating: {name}")
    print(f" Weights:    {weights}")
    print(f"{'─'*55}")

    if not Path(weights).exists():
        print(f"[SKIP] Weights not found: {weights}")
        return {}

    model = loader(weights)
    save_dir = OUTPUT_DIR / name

    t0 = time.perf_counter()
    results = model.val(
        data        = DATA_YAML,
        imgsz       = IMGSZ,
        batch       = 8 if name != "rtdetrl" else 4,
        device      = DEVICE,
        conf        = CONF,
        iou         = IOU,
        split       = "test",        # evaluate on test split
        save_json   = True,          # saves COCO-format predictions
        save_hybrid = False,
        plots       = True,          # saves confusion matrix + PR curve
        project     = str(OUTPUT_DIR),
        name        = name,
        verbose     = True,
    )
    elapsed = time.perf_counter() - t0

    # Extract scalar metrics
    box = results.box
    row = {
        "Model":          name,
        "mAP@0.5":        round(float(box.map50),  4),
        "mAP@0.5:0.95":   round(float(box.map),    4),
        "Precision":      round(float(box.mp),      4),
        "Recall":         round(float(box.mr),      4),
        "F1":             round(2 * float(box.mp) * float(box.mr)
                                / (float(box.mp) + float(box.mr) + 1e-9), 4),
        "Speed (ms/img)": round(elapsed / max(results.speed.get("inference", 1), 1), 2),
    }

    print(f"\n[{name}] mAP@0.5={row['mAP@0.5']}  "
          f"mAP@0.5:0.95={row['mAP@0.5:0.95']}  "
          f"P={row['Precision']}  R={row['Recall']}  F1={row['F1']}")

    return row


# ─── Per-class breakdown ──────────────────────────────────────────────────────

def print_per_class(name: str, cfg: dict) -> None:
    weights = cfg["weights"]
    loader  = cfg["loader"]

    if not Path(weights).exists():
        return

    model = loader(weights)
    results = model.val(
        data    = DATA_YAML,
        imgsz   = IMGSZ,
        batch   = 8 if name != "rtdetrl" else 4,
        device  = DEVICE,
        conf    = CONF,
        iou     = IOU,
        split   = "test",
        verbose = False,
    )

    print(f"\n── Per-class metrics: {name} ──────────────────────────────")
    names = model.names
    box   = results.box
    if hasattr(box, "ap_class_index") and box.ap_class_index is not None:
        rows = []
        for i, cls_idx in enumerate(box.ap_class_index):
            rows.append({
                "Class":    names[int(cls_idx)],
                "AP@0.5":   round(float(box.ap50[i]),  4),
                "AP@0.5:95":round(float(box.ap[i]),    4),
            })
        print(tabulate(rows, headers="keys", tablefmt="simple", floatfmt=".4f"))
    else:
        print("  (per-class data not available in this ultralytics version)")


# ─── Summary table ────────────────────────────────────────────────────────────

def print_summary(rows: list[dict]) -> None:
    if not rows:
        return

    df = pd.DataFrame(rows).set_index("Model")
    print(f"\n{'='*65}")
    print("  FINAL TEST RESULTS — ACCIDENT DETECTION")
    print(f"{'='*65}\n")
    print(tabulate(df, headers="keys", tablefmt="rounded_grid", floatfmt=".4f"))

    # Recommendation
    if "mAP@0.5" in df.columns and len(df) > 1:
        best_acc   = df["mAP@0.5"].idxmax()
        best_speed = df["Speed (ms/img)"].idxmin() if "Speed (ms/img)" in df.columns else None

        print(f"\n── Recommendation ─────────────────────────────────────────")
        print(f"  Best accuracy : {best_acc} (mAP@0.5 = {df.loc[best_acc, 'mAP@0.5']:.4f})")
        if best_speed:
            print(f"  Fastest model : {best_speed}")
        print(f"\n  For real-time accident detection on an RTX 3050:")
        print(f"  → If accuracy is priority   → {best_acc}")
        print(f"  → If speed is priority      → YOLOv11-nano (~120 FPS)")
        print(f"  → Balanced                  → YOLOv8s")

    # Save CSV
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "test_summary.csv"
    df.to_csv(csv_path)
    print(f"\n[Saved] {csv_path}")
    print(f"[Plots] Confusion matrices and PR curves saved in {OUTPUT_DIR}/*/\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=list(MODELS.keys()),
        default=None,
        help="Evaluate one specific model. Omit to evaluate all three."
    )
    args = parser.parse_args()

    print(f"\n{'='*65}")
    print("  MODEL TESTING — Accident Detection Benchmark")
    print(f"  Device: {'CUDA — ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"  Conf threshold: {CONF}  |  IoU threshold: {IOU}")
    print(f"{'='*65}")

    to_test = {args.model: MODELS[args.model]} if args.model else MODELS

    rows = []
    for name, cfg in to_test.items():
        row = evaluate_model(name, cfg)
        if row:
            rows.append(row)

    print_summary(rows)

    # Per-class breakdown (runs a second quick val pass)
    if not args.model:     # only when running all three to keep output clean
        print("\n" + "="*65)
        print("  PER-CLASS BREAKDOWN")
        print("="*65)
        for name, cfg in to_test.items():
            print_per_class(name, cfg)


if __name__ == "__main__":
    main()
