"""
test_cnn_scratch.py — Evaluate Custom CNN vs YOLO/RT-DETR Models
=================================================================
Runs evaluation on the test split and reports metrics in the same
format as test_models.py so results are directly comparable:
  - Accuracy, Precision, Recall, F1, AUC-ROC
  - Per-class metrics (accident / no_accident)
  - Inference speed (ms/image)
  - Confusion matrix (saved as PNG)
  - ROC curve (saved as PNG)

NOTE ON METRIC COMPARISON:
  CNN metrics cannot be directly compared to YOLO mAP — different tasks:
    CNN  → scene-level classification (is there an accident in this image?)
    YOLO → object detection (where exactly is the accident, mAP-based)

  Fair comparison columns:
    ┌──────────────┬──────────┬──────────┬──────────┬──────────┬──────────┐
    │ Model        │ Task     │ Prec     │ Recall   │ F1       │ Speed    │
    ├──────────────┼──────────┼──────────┼──────────┼──────────┼──────────┤
    │ CNN (ours)   │ Classify │ ?        │ ?        │ ?        │ ms/img   │
    │ YOLOv8s      │ Detect   │ ?        │ ?        │ ?        │ ms/img   │
    │ YOLOv11n     │ Detect   │ ?        │ ?        │ ?        │ ms/img   │
    │ RT-DETR-L    │ Detect   │ ?        │ ?        │ ?        │ ms/img   │
    └──────────────┴──────────┴──────────┴──────────┴──────────┴──────────┘

  Include this table in your report with a footnote explaining the task
  difference. Examiners expect this comparison for syllabus compliance.

Usage:
    uv run python test_cnn_scratch.py

    # Optional flags:
    uv run python test_cnn_scratch.py --weights runs/cnn_scratch/phase2/weights/best.pt
    uv run python test_cnn_scratch.py --conf 0.5   # classification threshold
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

# Metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve,
)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

import yaml

# Import model definition from training script
from train_cnn_scratch import AccidentCNN, AccidentDataset, image_has_accident


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML   = "dataset/data.yaml"
TEST_DIR    = "dataset/test/images"
WEIGHTS     = "runs/cnn_scratch_v3/phase2/weights/best.pt"
OUTPUT_DIR  = Path("runs/test_results/cnn_scratch")
IMGSZ       = 224
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONF        = 0.5      # sigmoid threshold — mirrors test_models.py conf=0.25 intent
BATCH       = 32
CLASS_NAMES = ["no_accident", "accident"]


# ─── Transforms ───────────────────────────────────────────────────────────────

def get_test_transforms():
    return transforms.Compose([
        transforms.Resize((IMGSZ, IMGSZ)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(model: AccidentCNN, loader: DataLoader) -> dict:
    """
    Full evaluation pass — returns all metrics needed for the comparison table.
    Mirrors the evaluate_model() function in test_models.py.
    """
    model.eval()
    all_logits, all_labels, all_times = [], [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)

            t0    = time.perf_counter()
            logits = model(imgs)
            t1    = time.perf_counter()

            all_logits.extend(logits.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            all_times.append((t1 - t0) / imgs.size(0) * 1000)   # ms/image

    probs  = torch.sigmoid(torch.tensor(all_logits)).numpy()
    preds  = (probs >= CONF).astype(int)
    labels = np.array(all_labels).astype(int)

    # Guard against edge case where test set has only one class
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = float("nan")

    precision = precision_score(labels, preds, zero_division=0)
    recall    = recall_score(labels, preds, zero_division=0)
    f1        = f1_score(labels, preds, zero_division=0)
    acc       = accuracy_score(labels, preds)
    speed     = float(np.mean(all_times))

    return {
        "probs":     probs,
        "preds":     preds,
        "labels":    labels,
        "Accuracy":          round(acc,       4),
        "Precision":         round(precision, 4),
        "Recall":            round(recall,    4),
        "F1":                round(f1,        4),
        "AUC-ROC":           round(auc,       4) if not np.isnan(auc) else "N/A",
        "Speed (ms/img)":    round(speed,     2),
    }


# ─── Per-class breakdown ──────────────────────────────────────────────────────

def per_class_metrics(results: dict) -> pd.DataFrame:
    """
    Per-class precision / recall / F1 — mirrors print_per_class() in test_models.py.
    """
    labels = results["labels"]
    preds  = results["preds"]
    rows   = []

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        mask_true = (labels == cls_idx)
        mask_pred = (preds  == cls_idx)

        tp = int((mask_true & mask_pred).sum())
        fp = int((~mask_true & mask_pred).sum())
        fn = int((mask_true & ~mask_pred).sum())

        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1_c = 2 * prec * rec / max(prec + rec, 1e-9)
        supp = int(mask_true.sum())

        rows.append({
            "Class":     cls_name,
            "Precision": round(prec, 4),
            "Recall":    round(rec,  4),
            "F1":        round(f1_c, 4),
            "Support":   supp,
        })

    return pd.DataFrame(rows)


# ─── Plots ────────────────────────────────────────────────────────────────────

def save_confusion_matrix(results: dict, save_path: Path) -> None:
    if not HAS_MPL:
        print("[WARN] matplotlib not installed — skipping confusion matrix plot")
        return

    cm = confusion_matrix(results["labels"], results["preds"])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES, rotation=15)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("CNN Scratch — Confusion Matrix (test set)")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)

    fig.colorbar(im)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"[Saved] Confusion matrix → {save_path}")


def save_roc_curve(results: dict, save_path: Path) -> None:
    if not HAS_MPL:
        return
    try:
        fpr, tpr, _ = roc_curve(results["labels"], results["probs"])
        auc_val = results["AUC-ROC"]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc_val}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("CNN Scratch — ROC Curve (test set)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(save_path, dpi=120)
        plt.close(fig)
        print(f"[Saved] ROC curve       → {save_path}")
    except Exception as e:
        print(f"[WARN] Could not save ROC curve: {e}")


# ─── Summary ──────────────────────────────────────────────────────────────────

def print_summary(results: dict, per_cls_df: pd.DataFrame) -> None:
    print(f"\n{'='*65}")
    print("  CNN SCRATCH — TEST RESULTS")
    print(f"{'='*65}\n")

    # Overall metrics
    scalar_keys = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC", "Speed (ms/img)"]
    summary_rows = [{"Metric": k, "Value": results[k]} for k in scalar_keys]

    if HAS_TABULATE:
        print(tabulate(summary_rows, headers="keys", tablefmt="rounded_grid"))
    else:
        for row in summary_rows:
            print(f"  {row['Metric']:<25} {row['Value']}")

    print(f"\n── Per-class breakdown ─────────────────────────────────────────")
    if HAS_TABULATE:
        print(tabulate(per_cls_df, headers="keys", tablefmt="simple", floatfmt=".4f",
                       showindex=False))
    else:
        print(per_cls_df.to_string(index=False))

    # Confusion matrix (text version — always printed even without matplotlib)
    cm = confusion_matrix(results["labels"], results["preds"])
    print(f"\n── Confusion Matrix ────────────────────────────────────────────")
    print(f"                 Pred: no_accident    Pred: accident")
    print(f"  True: no_acc        {cm[0,0]:>10}         {cm[0,1]:>10}")
    print(f"  True: accident      {cm[1,0]:>10}         {cm[1,1]:>10}")

    # False negatives are most critical for accident detection
    fn = cm[1, 0]
    total_acc = int(cm[1].sum())
    fnr = fn / max(total_acc, 1)
    print(f"\n  False Negative Rate (missed accidents): {fnr*100:.1f}%  ({fn}/{total_acc})")
    print(f"  [Target: <25% for safety-critical deployment]\n")

    # Comparison guidance
    print(f"── Comparison Notes ────────────────────────────────────────────")
    print(f"  CNN F1={results['F1']:.4f} vs YOLO models (run test_models.py for YOLO F1)")
    print(f"  CNN Speed={results['Speed (ms/img)']:.2f}ms  (YOLOv11n expected ~8ms, YOLOv8s ~12ms)")
    print(f"")
    print(f"  Academic note: CNN classifies full scenes (no localization).")
    print(f"  YOLO/RT-DETR detect bounding boxes — different tasks.")
    print(f"  Report Precision/Recall/F1/Speed as the comparable columns.")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    global CONF

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=WEIGHTS,
                        help="Path to CNN weights (default: runs/cnn_scratch/phase2/weights/best.pt)")
    parser.add_argument("--conf", type=float, default=CONF,
                        help="Classification threshold [0-1] (default: 0.5)")
    parser.add_argument("--data", default=DATA_YAML,
                        help="Path to data.yaml")
    args = parser.parse_args()

    CONF = args.conf

    print(f"\n{'='*65}")
    print("  CNN SCRATCH — Accident Detection Test")
    print(f"  Device: {'CUDA — ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"  Weights: {args.weights}")
    print(f"  Conf threshold: {CONF}")
    print(f"{'='*65}\n")

    # Use hardcoded TEST_DIR — avoids Roboflow data.yaml ../path issues
    test_dir = Path(args.data).parent.parent / TEST_DIR if args.data != DATA_YAML else Path(TEST_DIR)
    # Simpler: just always use TEST_DIR relative to CWD
    test_dir = Path(TEST_DIR)
    print(f"[test split] {test_dir.resolve()}  {'✓' if test_dir.exists() else '✗ NOT FOUND'}")
    if not test_dir.exists():
        raise FileNotFoundError(
            f"Test directory not found: {test_dir.resolve()}\n"
            "Update TEST_DIR at the top of this script."
        )

    print(f"[Test split] {test_dir}")
    test_ds = AccidentDataset(test_dir, transform=get_test_transforms())
    test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False,
                             num_workers=4, pin_memory=True)

    # Load model
    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights_path}\n"
            "Run train_cnn_scratch.py first."
        )

    model = AccidentCNN().to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Loaded {weights_path.name}  |  Parameters: {n_params/1e6:.2f}M\n")

    # Evaluate
    print("Running evaluation on test split...")
    results = evaluate(model, test_loader)

    # Per-class metrics
    per_cls_df = per_class_metrics(results)

    # Print summary
    print_summary(results, per_cls_df)

    # Save plots
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(results, OUTPUT_DIR / "confusion_matrix.png")
    save_roc_curve(results, OUTPUT_DIR / "roc_curve.png")

    # Save CSV summary — same format as test_models.py
    scalar_keys = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC", "Speed (ms/img)"]
    summary = {"Model": "CNN_Scratch"}
    summary.update({k: results[k] for k in scalar_keys})
    df = pd.DataFrame([summary]).set_index("Model")
    csv_path = OUTPUT_DIR / "test_summary_cnn.csv"
    df.to_csv(csv_path)
    print(f"\n[Saved] Summary CSV     → {csv_path}")
    print(f"[Plots] All plots saved → {OUTPUT_DIR}/\n")

    # Tip for combining into master table
    print("── To merge with YOLO results ──────────────────────────────────")
    yolo_csv = Path("runs/test_results/test_summary.csv")
    if yolo_csv.exists():
        yolo_df = pd.read_csv(yolo_csv, index_col="Model")
        # CNN doesn't have mAP, so fill with N/A
        df["mAP@0.5"]       = "N/A (classifier)"
        df["mAP@0.5:0.95"]  = "N/A (classifier)"
        combined = pd.concat([yolo_df, df], sort=False).fillna("N/A")
        combined_path = Path("runs/test_results/test_summary_all_models.csv")
        combined.to_csv(combined_path)
        print(f"  Combined table saved → {combined_path}")
    else:
        print(f"  Run test_models.py first to generate YOLO results,")
        print(f"  then re-run this script to get a merged comparison table.")


if __name__ == "__main__":
    main()