"""
YOLOv8s Fine-tuning for Accident Detection
===========================================
Fine-tuning strategy:
  Phase 1 (epochs 0-10):  Backbone frozen, only head trains  → fast warm-up
  Phase 2 (epochs 10-50): All layers unfrozen, low LR       → full fine-tune

Memory optimisations:
  - AMP (fp16) halves VRAM usage
  - batch=8, imgsz=640 keeps peak VRAM ~3.2 GB
  - cache=False avoids RAM overhead on a dataset this size
"""

import os
import torch
from pathlib import Path
from ultralytics import YOLO


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML      = r"Accident detection model.v2i.yolov8\data.yaml"
MODEL_WEIGHTS  = "yolov8s.pt"          # downloads automatically if not present
PROJECT_NAME   = "runs/yolov8s"
IMGSZ          = 640
DEVICE         = 0 if torch.cuda.is_available() else "cpu"

# Phase 1 — backbone frozen
PHASE1_EPOCHS  = 10
PHASE1_LR0     = 1e-3
PHASE1_LRF     = 0.1                   # lr_final = lr0 * lrf
PHASE1_FREEZE  = 10                    # freeze first 10 backbone layers (C2f blocks)
PHASE1_BATCH   = 8

# Phase 2 — full fine-tune
PHASE2_EPOCHS  = 40                    # total = phase1 + phase2 = 50 epochs
PHASE2_LR0     = 1e-4
PHASE2_LRF     = 0.01
PHASE2_BATCH   = 8


# ─── Helpers ──────────────────────────────────────────────────────────────────

def check_prerequisites():
    """Verify CUDA and dataset are available before starting."""
    print(f"\n{'='*60}")
    print("YOLOv8s — Accident Detection Fine-tuning")
    print(f"{'='*60}")

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU] {gpu}  |  VRAM: {vram:.1f} GB")
    else:
        print("[WARNING] CUDA not available — training on CPU (very slow)")

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(
            f"\nDataset not found at '{DATA_YAML}'.\n"
            "Export your Roboflow dataset in YOLOv8 format and place it in dataset/."
        )
    print(f"[DATA] Found: {DATA_YAML}\n")


def get_phase1_results_dir(project: str) -> Path:
    """Return the weights directory from the most recent phase-1 run."""
    runs = sorted(Path(project).glob("phase1*/weights"), key=os.path.getmtime)
    if not runs:
        raise FileNotFoundError("Phase-1 weights not found. Did Phase 1 complete?")
    return runs[-1]


# ─── Training ─────────────────────────────────────────────────────────────────

def train_phase1(model: YOLO) -> str:
    """
    Phase 1: Train head only.
    YOLOv8 'freeze' parameter freezes the first N backbone layers.
    freeze=10 keeps the first 10 C2f/Conv blocks frozen.
    """
    print("[Phase 1] Warming up — backbone frozen (freeze=10)")
    print(f"          Epochs: {PHASE1_EPOCHS}  |  LR: {PHASE1_LR0}  |  Batch: {PHASE1_BATCH}\n")

    results = model.train(
        data        = DATA_YAML,
        epochs      = PHASE1_EPOCHS,
        imgsz       = IMGSZ,
        batch       = PHASE1_BATCH,
        device      = DEVICE,
        freeze      = PHASE1_FREEZE,        # freeze first 10 backbone layers
        lr0         = PHASE1_LR0,
        lrf         = PHASE1_LRF,
        optimizer   = "AdamW",
        cos_lr      = True,                 # cosine annealing scheduler
        amp         = True,                 # mixed precision (fp16) — saves VRAM
        cache       = False,
        workers     = 4,
        project     = PROJECT_NAME,
        name        = "phase1",
        exist_ok    = True,
        mosaic      = 1.0,                  # mosaic augmentation on
        patience    = 0,                    # no early stopping in warm-up
        verbose     = True,
    )

    best_weights = Path(PROJECT_NAME) / "phase1" / "weights" / "best.pt"
    print(f"\n[Phase 1 Done] Best weights: {best_weights}\n")
    return str(best_weights)


def train_phase2(phase1_weights: str) -> None:
    """
    Phase 2: Unfreeze all layers and fine-tune with a lower learning rate.
    Loads phase-1 best weights so we keep the warmed-up head.
    """
    print("[Phase 2] Full fine-tune — all layers unfrozen")
    print(f"          Epochs: {PHASE2_EPOCHS}  |  LR: {PHASE2_LR0}  |  Batch: {PHASE2_BATCH}\n")

    model = YOLO(phase1_weights)           # resume from phase-1 best

    results = model.train(
        data        = DATA_YAML,
        epochs      = PHASE2_EPOCHS,
        imgsz       = IMGSZ,
        batch       = PHASE2_BATCH,
        device      = DEVICE,
        freeze      = 0,                    # no freezing — full model trains
        lr0         = PHASE2_LR0,
        lrf         = PHASE2_LRF,
        optimizer   = "AdamW",
        cos_lr      = True,
        amp         = True,
        cache       = False,
        workers     = 4,
        project     = PROJECT_NAME,
        name        = "phase2",
        exist_ok    = True,
        mosaic      = 1.0,
        close_mosaic= 10,                   # disable mosaic for last 10 epochs
        patience    = 15,                   # early stopping if no improvement
        weight_decay= 5e-4,
        label_smoothing = 0.1,
        verbose     = True,
    )

    best = Path(PROJECT_NAME) / "phase2" / "weights" / "best.pt"
    print(f"\n[Phase 2 Done] Final best weights: {best}")
    print("[YOLOv8s] Training complete.\n")

    # Print final metrics summary
    metrics = results.results_dict
    print("── Final Metrics ──────────────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<30} {v:.4f}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    check_prerequisites()

    # Load pretrained YOLOv8s
    model = YOLO(MODEL_WEIGHTS)
    print(f"[Model] Loaded {MODEL_WEIGHTS}  |  Parameters: {sum(p.numel() for p in model.model.parameters()):,}\n")

    # Two-phase fine-tuning
    phase1_weights = train_phase1(model)
    train_phase2(phase1_weights)


if __name__ == "__main__":
    main()
