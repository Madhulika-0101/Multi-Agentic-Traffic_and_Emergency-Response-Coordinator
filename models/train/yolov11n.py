"""
YOLOv11-nano Fine-tuning for Accident Detection (v4 — RTX 4070 Optimized)
=======================================================================
Hardware: NVIDIA RTX 4070 Laptop (~8GB VRAM) | 24GB System RAM

CRASH PREVENTION APPLIED:
  1. cache=False: Prevents PyTorch multiprocessing from duplicating cached tensors
     across workers, which was exhausting your 24GB System RAM (OS KILL).
  2. workers=4: Safe CPU concurrency limit.
  3. Batch=32: Safely saturated for 8GB VRAM without risking OOM.
  4. Robust Weight Search: Prevents FileNotFoundError if Ultralytics alters paths.
"""

import torch
import pandas as pd
import numpy as np
from pathlib import Path
from ultralytics import YOLO

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_YAML = "dataset/data.yaml"
MODEL_WEIGHTS = "yolo11n.pt"
PROJECT_NAME = "runs/yolov11n_rtx4070"
IMGSZ = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"

PHASE1_EPOCHS = 15
PHASE1_LR0 = 1e-3
PHASE1_LRF = 0.1
PHASE1_FREEZE = 9
PHASE1_BATCH = 32  # Safe for 8GB VRAM

PHASE2_EPOCHS = 30
PHASE2_LR0 = 1e-4
PHASE2_LRF = 0.01
PHASE2_BATCH = 32  # Safe for 8GB VRAM


# ─── Helpers ──────────────────────────────────────────────────────────────────
def check_prerequisites():
    print(f"\n{'=' * 62}")
    print("YOLOv11-nano — RTX 4070 Optimized Pipeline (RAM Safe)")
    print(f"{'=' * 62}")
    if torch.cuda.is_available():
        print(
            f"[GPU]  {torch.cuda.get_device_name(0)}  |  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        )
    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(f"\nDataset not found at '{DATA_YAML}'.")


def generate_plots(csv_path: Path, save_dir: Path, title: str):
    if not HAS_MPL or not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    epochs = df["epoch"]
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standard Training Curves
    t_loss = df["train/box_loss"]
    v_loss = df["val/box_loss"]
    map50 = df["metrics/mAP50(B)"]
    gap = v_loss - t_loss

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"{title} — Standard Metrics", fontsize=13)
    axes[0].plot(epochs, t_loss, label="Train Box Loss", color="steelblue", lw=2)
    axes[0].plot(epochs, v_loss, label="Val Box Loss", color="orangered", lw=2)
    axes[0].set_title("Box Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, map50, label="mAP@0.5", color="forestgreen", lw=2)
    axes[1].set_title("Validation mAP@0.5")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    colors = ["green" if g <= 0.05 else "orange" if g <= 0.15 else "red" for g in gap]
    axes[2].bar(epochs, gap, color=colors, alpha=0.7)
    axes[2].axhline(0.05, color="orange", lw=1, linestyle="--")
    axes[2].axhline(0.15, color="red", lw=1, linestyle="--")
    axes[2].set_title("Val−Train Loss Gap")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "standard_curves.png", dpi=120)
    plt.close(fig)

    # 2. Creative Plot: Convergence Velocity (Loss Derivative)
    try:
        velocity = np.gradient(t_loss)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(epochs, velocity, color="crimson", lw=2, label="Velocity (Derivative)")
        ax.axhline(0, color="black", linestyle="--", alpha=0.5)
        ax.fill_between(
            epochs,
            0,
            velocity,
            where=(velocity < 0),
            color="green",
            alpha=0.3,
            label="Improving",
        )
        ax.fill_between(
            epochs,
            0,
            velocity,
            where=(velocity > 0),
            color="red",
            alpha=0.3,
            label="Degrading (Overfit Warning)",
        )
        ax.set_title(f"{title} — Loss Convergence Velocity")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Rate of Change")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(save_dir / "convergence_velocity.png", dpi=120)
        plt.close(fig)
    except Exception as e:
        print(f"[WARN] Velocity plot failed: {e}")

    # 3. Creative Plot: Radar Performance Chart
    try:
        p = df["metrics/precision(B)"].iloc[-1]
        r = df["metrics/recall(B)"].iloc[-1]
        m50 = df["metrics/mAP50(B)"].iloc[-1]
        m95 = df["metrics/mAP50-95(B)"].iloc[-1]
        labels = np.array(["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"])
        stats = np.array([p, r, m50, m95])
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
        stats = np.concatenate((stats, [stats[0]]))
        angles = np.concatenate((angles, [angles[0]]))

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        ax.fill(angles, stats, color="indigo", alpha=0.25)
        ax.plot(angles, stats, color="indigo", linewidth=2)
        ax.set_yticklabels([])
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels)
        ax.set_title(f"{title} — Final Performance Radar", y=1.1)
        fig.tight_layout()
        fig.savefig(save_dir / "performance_radar.png", dpi=120)
        plt.close(fig)
    except Exception as e:
        print(f"[WARN] Radar plot failed: {e}")

    print(f"\n  [Plots Saved] → {save_dir}/")


def find_best_weights(save_dir: Path) -> str:
    best, last = save_dir / "weights" / "best.pt", save_dir / "weights" / "last.pt"
    if best.exists():
        return str(best)
    if last.exists():
        return str(last)
    pt_files = list(save_dir.rglob("*.pt"))
    if pt_files:
        return str(pt_files[0])
    raise FileNotFoundError(f"Could not find any .pt weights in {save_dir}.")


# ─── Training ─────────────────────────────────────────────────────────────────
def train_phase1(model: YOLO) -> str:
    print(f"\n[Phase 1] Backbone frozen (freeze=9) — head warm-up")
    results = model.train(
        data=DATA_YAML,
        epochs=PHASE1_EPOCHS,
        imgsz=IMGSZ,
        batch=PHASE1_BATCH,
        device=DEVICE,
        freeze=PHASE1_FREEZE,
        lr0=PHASE1_LR0,
        lrf=PHASE1_LRF,
        warmup_epochs=3,
        optimizer="AdamW",
        cos_lr=True,
        amp=True,
        cache=False,
        workers=4,
        project=PROJECT_NAME,
        name="phase1",
        exist_ok=True,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        weight_decay=2e-3,
        dropout=0.1,
        patience=0,
        verbose=True,
    )
    return find_best_weights(Path(results.save_dir))


def train_phase2(phase1_weights: str) -> None:
    print(f"\n[Phase 2] Full fine-tune — all layers unfrozen")
    model = YOLO(phase1_weights)
    results = model.train(
        data=DATA_YAML,
        epochs=PHASE2_EPOCHS,
        imgsz=IMGSZ,
        batch=PHASE2_BATCH,
        device=DEVICE,
        freeze=0,
        lr0=PHASE2_LR0,
        lrf=PHASE2_LRF,
        warmup_epochs=3,
        optimizer="AdamW",
        cos_lr=True,
        amp=True,
        cache=False,
        workers=4,
        project=PROJECT_NAME,
        name="phase2",
        exist_ok=True,
        mosaic=1.0,
        close_mosaic=5,
        mixup=0.2,
        copy_paste=0.25,
        erasing=0.3,
        weight_decay=2e-3,
        dropout=0.1,
        label_smoothing=0.1,
        patience=10,
        verbose=True,
    )

    # Generate Plots
    csv_path = Path(results.save_dir) / "results.csv"
    generate_plots(csv_path, Path(PROJECT_NAME) / "plots", "YOLOv11-nano (Phase 2)")

    # EXPORT TO ONNX
    print(f"\n[Export] Converting best weights to ONNX format...")
    best_weights = find_best_weights(Path(results.save_dir))
    export_model = YOLO(best_weights)
    onnx_path = export_model.export(
        format="onnx", imgsz=IMGSZ, dynamic=False, simplify=True
    )
    print(f"[Export Complete] ONNX saved to: {onnx_path}")


def main():
    check_prerequisites()
    model = YOLO(MODEL_WEIGHTS)
    phase1_weights = train_phase1(model)
    train_phase2(phase1_weights)


if __name__ == "__main__":
    main()
