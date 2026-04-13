"""
RT-DETRv2-s Phase 2 Only (Ultra-Low RAM Version)
================================================
Starts Phase 2 using the completed Phase 1 weights.
Aggressively restricts memory duplication to prevent 32GB RAM exhaustion.
"""

import os

# ─── CRITICAL RAM SAVERS ──────────────────────────────────────────────────────
# Force CPU libraries to use a single thread to prevent background memory ballooning
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch
from pathlib import Path

try:
    from ultralytics import RTDETR
except ImportError:
    from ultralytics.models.rtdetr import RTDETR

# ─── Config ───────────────────────────────────────────────────────────────────

# EXACT path to your successful Phase 1 weights
PHASE1_WEIGHTS = "/home/aniruddh/projects/Multi-Agentic-Traffic_and_Emergency-Response-Coordinator/runs/detect/runs/rtdetrv2s/phase1/weights/best.pt"
DATA_YAML = r"dataset/Accident detection model.v2i.yolov8/data.yaml"
PROJECT_NAME = "runs/detect/runs/rtdetrv2s"
IMGSZ = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Phase 2 settings
PHASE2_EPOCHS = 40
PHASE2_LR0 = 1e-4
PHASE2_LRF = 0.01
PHASE2_BATCH = 8

# ─── Main ─────────────────────────────────────────────────────────────────────


def main():
    print(f"\n{'=' * 70}")
    print("RT-DETRv2-s — Starting Phase 2 (Ultra-Low RAM Version)")
    print(f"{'=' * 70}\n")

    if not Path(PHASE1_WEIGHTS).exists():
        raise FileNotFoundError(
            f"[ERROR] Phase 1 weights not found at '{PHASE1_WEIGHTS}'."
        )

    model = RTDETR(PHASE1_WEIGHTS)

    # Unfreeze all parameters for Phase 2
    for param in model.model.parameters():
        param.requires_grad = True

    print("[PHASE 2] FULL FINE-TUNE: End-to-End Optimization")
    print("          (Workers=1 | Multi-threading Restricted | Cache Disabled)\n")

    # Train Phase 2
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
        cache=False,  # Keep disk caching off
        deterministic=False,  # Fast cuDNN
        workers=1,  # CRITICAL FIX: Dropped to 1 to drastically cut RAM usage
        project=PROJECT_NAME,
        name="phase2_fixed",
        exist_ok=True,
        mosaic=0.5,
        close_mosaic=10,
        patience=15,
        weight_decay=1e-4,
        label_smoothing=0.1,
        verbose=True,
    )

    best = Path(PROJECT_NAME) / "phase2_fixed" / "weights" / "best.pt"
    print(f"\n[PHASE 2 COMPLETE] Final robust weights saved to: {best}")


if __name__ == "__main__":
    main()
