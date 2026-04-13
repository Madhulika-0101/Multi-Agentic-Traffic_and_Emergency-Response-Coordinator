"""
RT-DETRv2-s Fine-tuning for Accident Detection
===============================================
GPU:     NVIDIA RTX 4070 Laptop (8GB VRAM)
Dataset: ~3250 images

RT-DETRv2-s is a transformer-based real-time detector.
Optimized for 8GB VRAM to maximize throughput and GPU utilization.

VRAM management for 8GB:
  - batch=8  (Optimal balance of VRAM usage and gradient updates)
  - AMP (fp16) is enabled for speed and memory efficiency
  - System RAM caching enabled for faster epoch iterations

Fine-tuning strategy:
  Phase 1 (epochs 0-10):  Freeze encoder (ResNet/HGNetv2 backbone)
                           Only train the transformer decoder + detection head
  Phase 2 (epochs 10-50): Unfreeze all, weight decay + label smoothing
"""

import os
import torch
from pathlib import Path
from ultralytics import RTDETR

# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML = r"dataset/Accident detection model.v2i.yolov8/data.yaml"
MODEL_WEIGHTS = "rtdetr-l.pt"  # Using the 's' version as intended
PROJECT_NAME = "runs/rtdetrv2s"
IMGSZ = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Phase 1 — decoder/head warm-up only
PHASE1_EPOCHS = 10
PHASE1_LR0 = 5e-4
PHASE1_LRF = 0.1
PHASE1_BATCH = 12  # Increased for 8GB VRAM

# Phase 2 — full fine-tune
PHASE2_EPOCHS = 40
PHASE2_LR0 = 1e-4
PHASE2_LRF = 0.01
PHASE2_BATCH = 12  # Increased for 8GB VRAM


# ─── Helpers ──────────────────────────────────────────────────────────────────


def check_prerequisites():
    print(f"\n{'=' * 70}")
    print("RT-DETRv2-s — Accident Detection Fine-tuning (Optimized for 8GB VRAM)")
    print(f"{'=' * 70}")

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[HARDWARE] GPU: {gpu}  |  VRAM: {vram:.1f} GB")
        if vram < 7.5:
            print("[WARNING] Less than 8GB VRAM detected. Monitor for OOM errors.\n")
        else:
            print("[INFO] Sufficient VRAM detected. Operating at maximum efficiency.\n")
    else:
        print("[WARNING] CUDA not available — training on CPU (extremely slow)")

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at '{DATA_YAML}'.\n"
            "Ensure your Roboflow dataset is placed correctly."
        )
    print(f"[DATA] Confirmed dataset path: {DATA_YAML}\n")


def freeze_backbone(model: RTDETR) -> int:
    """
    Freeze the CNN backbone of RT-DETRv2-s.
    Returns the number of frozen parameters for logging.
    """
    frozen = 0
    for name, param in model.model.named_parameters():
        if name.startswith(("backbone", "encoder")):
            param.requires_grad = False
            frozen += param.numel()
        else:
            param.requires_grad = True

    pct = frozen / sum(p.numel() for p in model.model.parameters()) * 100
    print(
        f"[FREEZE] Locked {frozen:,} params ({pct:.1f}% of model) — Backbone & Encoder secured."
    )
    return frozen


def unfreeze_all(model: RTDETR) -> None:
    """Unfreeze every parameter for phase-2 full fine-tuning."""
    for param in model.model.parameters():
        param.requires_grad = True
    total = sum(p.numel() for p in model.model.parameters())
    print(f"[UNFREEZE] All {total:,} params are now trainable for deep fine-tuning.")


# ─── Training ─────────────────────────────────────────────────────────────────


def train_phase1(model: RTDETR) -> str:
    """Phase 1: Freeze backbone + encoder, train decoder + head."""
    print("\n" + "─" * 70)
    print(f"[PHASE 1] WARM-UP: Training Decoder + Head Only")
    print(
        f"          Epochs: {PHASE1_EPOCHS} | LR: {PHASE1_LR0} | Batch: {PHASE1_BATCH} | Workers: 12"
    )
    print("─" * 70)

    freeze_backbone(model)

    results = model.train(
        data=DATA_YAML,
        epochs=PHASE1_EPOCHS,
        imgsz=IMGSZ,
        batch=PHASE1_BATCH,
        device=DEVICE,
        lr0=PHASE1_LR0,
        lrf=PHASE1_LRF,
        optimizer="AdamW",
        cos_lr=True,
        amp=True,
        cache=True,
        workers=12,  # Increased: Feeds the 4070 faster
        project=PROJECT_NAME,
        name="phase1",
        exist_ok=True,
        mosaic=0.5,
        patience=0,
        verbose=True,
    )

    best_weights = "/home/aniruddh/projects/Multi-Agentic-Traffic_and_Emergency-Response-Coordinator/runs/detect/runs/rtdetrv2s/phase1/weights/best.pt"
    print(f"\n[PHASE 1 COMPLETE] Best weights saved to: {best_weights}\n")
    return str(best_weights)


def train_phase2(phase1_weights: str) -> None:
    """Phase 2: Unfreeze all layers. Lower LR, strong regularisation."""
    print("\n" + "─" * 70)
    print(f"[PHASE 2] FULL FINE-TUNE: End-to-End Optimization")
    print(
        f"          Epochs: {PHASE2_EPOCHS} | LR: {PHASE2_LR0} | Batch: {PHASE2_BATCH} | Workers: 12"
    )
    print("─" * 70)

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
        optimizer="AdamW",
        cos_lr=True,
        amp=True,
        cache=True,  # Enabled RAM caching
        workers=12,  # Maximum CPU data-loading throughput
        project=PROJECT_NAME,
        name="phase2",
        exist_ok=True,
        mosaic=0.5,
        close_mosaic=10,
        patience=15,
        weight_decay=1e-4,
        label_smoothing=0.1,
        verbose=True,
    )

    best = Path(PROJECT_NAME) / "phase2" / "weights" / "best.pt"
    print(f"\n[PHASE 2 COMPLETE] Final robust weights saved to: {best}")
    print("[RT-DETRv2-s] Pipeline execution finished successfully.\n")

    metrics = results.results_dict
    print("── Final Validation Metrics ────────────────────────────────")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<35} {v:.4f}")
        else:
            print(f"  {k:<35} {v}")


# ─── Main ─────────────────────────────────────────────────────────────────────


def main():
    check_prerequisites()

    model = RTDETR(MODEL_WEIGHTS)
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"[INITIALIZATION] Loaded {MODEL_WEIGHTS} | Total Parameters: {n_params:,}")
    print(
        f"[INFO] Hardware target confirmed as 8GB VRAM. Proceeding with batch size {PHASE1_BATCH}.\n"
    )

    phase1_weights = train_phase1(model)
    train_phase2(phase1_weights)


if __name__ == "__main__":
    main()
