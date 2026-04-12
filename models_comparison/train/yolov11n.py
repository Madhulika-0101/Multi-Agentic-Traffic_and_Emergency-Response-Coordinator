"""
YOLOv11-nano (YOLOv11n) Fine-tuning for Accident Detection
===========================================================
YOLOv11n is the lightest model in the comparison.
Peak VRAM: ~1.8 GB — leaves plenty of headroom on a 4GB card.
Tradeoff: lower accuracy ceiling but fastest inference (~120 FPS on RTX 3050).

Fine-tuning strategy:
  Phase 1 (epochs 0-10):  Freeze backbone (freeze=9, YOLOv11n is shallower)
  Phase 2 (epochs 10-60): Unfreeze all, longer schedule to compensate small capacity
"""

import os
import torch
from pathlib import Path
from ultralytics import YOLO


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML      = r"Accident detection model.v2i.yolov8\data.yaml"
MODEL_WEIGHTS  = "yolo11n.pt"            # YOLOv11-nano pretrained weights
PROJECT_NAME   = "runs/yolov11n"
IMGSZ          = 640
DEVICE         = 0 if torch.cuda.is_available() else "cpu"

# Phase 1 — head warm-up
PHASE1_EPOCHS  = 10
PHASE1_LR0     = 1e-3
PHASE1_LRF     = 0.1
PHASE1_FREEZE  = 9                       # YOLOv11n backbone has ~9 major blocks
PHASE1_BATCH   = 16                      # nano is small — can afford larger batch

# Phase 2 — full fine-tune (longer for nano to compensate smaller capacity)
PHASE2_EPOCHS  = 50
PHASE2_LR0     = 1e-4
PHASE2_LRF     = 0.01
PHASE2_BATCH   = 16


# ─── Helpers ──────────────────────────────────────────────────────────────────

def check_prerequisites():
    print(f"\n{'='*60}")
    print("YOLOv11-nano — Accident Detection Fine-tuning")
    print(f"{'='*60}")

    if torch.cuda.is_available():
        gpu  = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU] {gpu}  |  VRAM: {vram:.1f} GB")
    else:
        print("[WARNING] CUDA not available — training on CPU")

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(
            f"\nDataset not found at '{DATA_YAML}'.\n"
            "Export your Roboflow dataset in YOLOv8 format and place it in dataset/."
        )
    print(f"[DATA] Found: {DATA_YAML}\n")


# ─── Training ─────────────────────────────────────────────────────────────────

def train_phase1(model: YOLO) -> str:
    """
    Phase 1: Freeze backbone, train detection head only.
    YOLOv11n has fewer layers than YOLOv8s so freeze=9 covers the backbone.
    """
    print("[Phase 1] Warming up — backbone frozen (freeze=9)")
    print(f"          Epochs: {PHASE1_EPOCHS}  |  LR: {PHASE1_LR0}  |  Batch: {PHASE1_BATCH}\n")

    results = model.train(
        data        = DATA_YAML,
        epochs      = PHASE1_EPOCHS,
        imgsz       = IMGSZ,
        batch       = PHASE1_BATCH,
        device      = DEVICE,
        freeze      = PHASE1_FREEZE,
        lr0         = PHASE1_LR0,
        lrf         = PHASE1_LRF,
        optimizer   = "AdamW",
        cos_lr      = True,
        amp         = True,
        cache       = False,
        workers     = 4,
        project     = PROJECT_NAME,
        name        = "phase1",
        exist_ok    = True,
        mosaic      = 1.0,
        patience    = 0,
        verbose     = True,
    )

    best_weights = Path(PROJECT_NAME) / "phase1" / "weights" / "best.pt"
    print(f"\n[Phase 1 Done] Best weights: {best_weights}\n")
    return str(best_weights)


def train_phase2(phase1_weights: str) -> None:
    """
    Phase 2: Unfreeze all layers.
    Slightly longer schedule (50 epochs) for nano since its smaller capacity
    means it needs more gradient steps to converge.
    Also uses mixup augmentation to help nano generalise better.
    """
    print("[Phase 2] Full fine-tune — all layers unfrozen")
    print(f"          Epochs: {PHASE2_EPOCHS}  |  LR: {PHASE2_LR0}  |  Batch: {PHASE2_BATCH}\n")

    model = YOLO(phase1_weights)

    results = model.train(
        data            = DATA_YAML,
        epochs          = PHASE2_EPOCHS,
        imgsz           = IMGSZ,
        batch           = PHASE2_BATCH,
        device          = DEVICE,
        freeze          = 0,
        lr0             = PHASE2_LR0,
        lrf             = PHASE2_LRF,
        optimizer       = "AdamW",
        cos_lr          = True,
        amp             = True,
        cache           = False,
        workers         = 4,
        project         = PROJECT_NAME,
        name            = "phase2",
        exist_ok        = True,
        mosaic          = 1.0,
        close_mosaic    = 10,
        mixup           = 0.1,            # mild mixup to help nano generalise
        copy_paste      = 0.1,            # copy-paste augmentation
        patience        = 15,
        weight_decay    = 5e-4,
        label_smoothing = 0.1,
        verbose         = True,
    )

    best = Path(PROJECT_NAME) / "phase2" / "weights" / "best.pt"
    print(f"\n[Phase 2 Done] Final best weights: {best}")
    print("[YOLOv11n] Training complete.\n")

    metrics = results.results_dict
    print("── Final Metrics ──────────────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<30} {v:.4f}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    check_prerequisites()

    model = YOLO(MODEL_WEIGHTS)
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"[Model] Loaded {MODEL_WEIGHTS}  |  Parameters: {n_params:,}\n")

    phase1_weights = train_phase1(model)
    train_phase2(phase1_weights)


if __name__ == "__main__":
    main()
