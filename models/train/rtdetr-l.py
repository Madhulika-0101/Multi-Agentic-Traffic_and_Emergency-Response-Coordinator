"""
RT-DETR-L Fine-tuning for Accident Detection (v4 — RTX 4070 Optimized)
====================================================================
Hardware: NVIDIA RTX 4070 Laptop (8GB VRAM) | 24GB System RAM
"""

import torch
import pandas as pd
import numpy as np
from pathlib import Path
from ultralytics import RTDETR

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_YAML = "dataset/data.yaml"
MODEL_WEIGHTS = "rtdetr-l.pt"
PROJECT_NAME = "runs/rtdetrl_rtx4070"
IMGSZ = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"

PHASE1_EPOCHS = 22
PHASE1_LR0 = 1e-4
PHASE1_LRF = 0.1
PHASE1_WARMUP_EPOCHS = 5
PHASE1_WARMUP_BIAS = 0.1
PHASE1_BATCH = 8

PHASE2_EPOCHS = 75
PHASE2_LR0 = 4e-5
PHASE2_LRF = 0.01
PHASE2_WARMUP_EPOCHS = 8
PHASE2_WARMUP_BIAS = 0.05
PHASE2_BATCH = 8


# ─── Helpers ──────────────────────────────────────────────────────────────────
def generate_plots(csv_path: Path, save_dir: Path, title: str):
    if not HAS_MPL or not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    epochs = df["epoch"]
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standard Metrics (RT-DETR uses GIoU loss primarily)
    t_loss = df["train/giou_loss"]
    v_loss = df["val/giou_loss"]
    map50 = df["metrics/mAP50(B)"]
    gap = v_loss - t_loss

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"{title} — Standard Metrics", fontsize=13)
    axes[0].plot(epochs, t_loss, label="Train GIoU Loss", color="steelblue", lw=2)
    axes[0].plot(epochs, v_loss, label="Val GIoU Loss", color="orangered", lw=2)
    axes[0].set_title("GIoU Loss")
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

    # 2. Convergence Velocity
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
            label="Degrading",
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

    # 3. Radar Chart
    try:
        p, r = df["metrics/precision(B)"].iloc[-1], df["metrics/recall(B)"].iloc[-1]
        m50, m95 = df["metrics/mAP50(B)"].iloc[-1], df["metrics/mAP50-95(B)"].iloc[-1]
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


def find_best_weights(save_dir: Path) -> str:
    best, last = save_dir / "weights" / "best.pt", save_dir / "weights" / "last.pt"
    if best.exists():
        return str(best)
    if last.exists():
        return str(last)
    pt_files = list(save_dir.rglob("*.pt"))
    if pt_files:
        return str(pt_files[0])
    raise FileNotFoundError(f"Could not find any .pt weights in {save_dir}")


def freeze_backbone_only(model: RTDETR) -> None:
    for name, param in model.model.named_parameters():
        param.requires_grad = not name.startswith("backbone")


def unfreeze_all(model: RTDETR) -> None:
    for param in model.model.parameters():
        param.requires_grad = True


# ─── Training ─────────────────────────────────────────────────────────────────
def train_phase1(model: RTDETR) -> str:
    print(f"\n[Phase 1] Backbone-only freeze — encoder + decoder train")
    freeze_backbone_only(model)
    results = model.train(
        data=DATA_YAML,
        epochs=PHASE1_EPOCHS,
        imgsz=IMGSZ,
        batch=PHASE1_BATCH,
        device=DEVICE,
        lr0=PHASE1_LR0,
        lrf=PHASE1_LRF,
        warmup_epochs=PHASE1_WARMUP_EPOCHS,
        warmup_bias_lr=PHASE1_WARMUP_BIAS,
        optimizer="AdamW",
        cos_lr=True,
        amp=True,
        cache=False,
        workers=4,
        project=PROJECT_NAME,
        name="phase1",
        exist_ok=True,
        mosaic=0.0,
        weight_decay=5e-4,
        verbose=True,
    )
    return find_best_weights(Path(results.save_dir))


def train_phase2(phase1_weights: str) -> None:
    print(f"\n[Phase 2] Full fine-tune — all layers unfrozen")
    model = RTDETR(phase1_weights)
    unfreeze_all(model)
    results = model.train(
        data=DATA_YAML,
        epochs=PHASE2_EPOCHS,
        imgsz=IMGSZ,
        batch=PHASE2_BATCH,
        device=DEVICE,
        lr0=PHASE2_LR0,
        lrf=PHASE2_LRF,
        warmup_epochs=PHASE2_WARMUP_EPOCHS,
        warmup_bias_lr=PHASE2_WARMUP_BIAS,
        optimizer="AdamW",
        cos_lr=True,
        amp=True,
        cache=False,
        workers=4,
        project=PROJECT_NAME,
        name="phase2",
        exist_ok=True,
        mosaic=0.3,
        close_mosaic=15,
        mixup=0.05,
        copy_paste=0.1,
        patience=30,
        weight_decay=8e-4,
        label_smoothing=0.05,
        verbose=True,
    )

    csv_path = Path(results.save_dir) / "results.csv"
    generate_plots(csv_path, Path(PROJECT_NAME) / "plots", "RT-DETR-L (Phase 2)")

    # EXPORT TO ONNX
    print(f"\n[Export] Converting best weights to ONNX format...")
    best_weights = find_best_weights(Path(results.save_dir))
    export_model = RTDETR(best_weights)
    onnx_path = export_model.export(
        format="onnx", imgsz=IMGSZ, dynamic=False, simplify=True
    )
    print(f"[Export Complete] ONNX saved to: {onnx_path}")


def main():
    model = RTDETR(MODEL_WEIGHTS)
    phase1_weights = train_phase1(model)
    train_phase2(phase1_weights)


if __name__ == "__main__":
    main()
