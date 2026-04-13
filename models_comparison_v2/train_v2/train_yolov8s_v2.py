"""
YOLOv8s Fine-tuning for Accident Detection (v2 — overfitting fix)
==================================================================
GPU:     NVIDIA RTX 3050 Laptop (4GB VRAM)
Dataset: ~3250 images

WHY THE PREVIOUS RUN OVERFIT (gap = 0.84 by epoch 39):
  1. Val box loss flatlined at ~2.05–2.08 from epoch 5 onward while
     train loss kept falling 1.93 → 1.22 — classic overfitting pattern.
  2. Val mAP@0.5 peaked at 0.759 around epoch 20 and never improved
     for the remaining 19 epochs — those epochs purely memorised training data.
  3. weight_decay=5e-4 was too weak to regularise a model this size.
  4. No mixup / copy_paste augmentation — model memorised individual images.
  5. Early stopping monitored mAP50 which oscillated (never triggered),
     missing the real overfitting signal in the loss divergence.
  6. Phase 2 ran 40 epochs — 20 epochs too many given the plateau at epoch 20.

FIXES APPLIED:
  - weight_decay: 5e-4 → 2e-3       (4x stronger L2 regularisation)
  - dropout: 0.0 → 0.1               (head dropout, reduces memorisation)
  - mixup: 0.0 → 0.15                (composite image augmentation)
  - copy_paste: 0.0 → 0.2            (scene-level generalisation)
  - Phase 2 epochs: 40 → 25          (stop before the overfit tail)
  - patience: 15 → 10                (tighter early stopping)
  - Phase 1 epochs: 10 → 12          (slightly longer warm-up)
  - hsv_s / hsv_v boosted slightly   (more colour diversity)
  - erasing: 0.0 → 0.3               (random erasing = occlusion robustness)
"""

import torch
from pathlib import Path
from ultralytics import YOLO


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML     = "dataset/data.yaml"
MODEL_WEIGHTS = "yolov8s.pt"
PROJECT_NAME  = "runs/yolov8s_v2"
IMGSZ         = 640
DEVICE        = 0 if torch.cuda.is_available() else "cpu"

# Phase 1 — backbone frozen, head warm-up
PHASE1_EPOCHS  = 12          # was 10 — slightly longer warm-up
PHASE1_LR0     = 1e-3
PHASE1_LRF     = 0.1
PHASE1_FREEZE  = 10          # freeze first 10 backbone layers (C2f blocks)
PHASE1_BATCH   = 8

# Phase 2 — full fine-tune with strong regularisation
PHASE2_EPOCHS  = 25          # was 40 — val mAP plateaued at epoch 20 last run
PHASE2_LR0     = 1e-4
PHASE2_LRF     = 0.01
PHASE2_BATCH   = 8


# ─── Helpers ──────────────────────────────────────────────────────────────────

def check_prerequisites():
    print(f"\n{'='*62}")
    print("YOLOv8s — Fine-tuning v2 (overfitting fix)")
    print(f"{'='*62}")

    if torch.cuda.is_available():
        gpu  = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU]  {gpu}  |  VRAM: {vram:.1f} GB")
    else:
        print("[WARN] CUDA not available — training on CPU")

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(
            f"\nDataset not found at '{DATA_YAML}'.\n"
            "Export your Roboflow dataset in YOLOv8 format and place it in dataset/."
        )
    print(f"[DATA] Found: {DATA_YAML}")
    print(f"\n[Changes vs v1]")
    print(f"  weight_decay : 5e-4  → 2e-3   (4x stronger regularisation)")
    print(f"  dropout      : 0.0   → 0.1    (head dropout)")
    print(f"  mixup        : 0.0   → 0.15   (composite augmentation)")
    print(f"  copy_paste   : 0.0   → 0.2    (scene generalisation)")
    print(f"  erasing      : 0.0   → 0.3    (occlusion robustness)")
    print(f"  phase2 epochs: 40    → 25     (stops before overfit tail)\n")


# ─── Training ─────────────────────────────────────────────────────────────────

def train_phase1(model: YOLO) -> str:
    """
    Phase 1: Freeze backbone (first 10 layers), train head only.
    Augmentation kept light — model is adapting to domain, not yet generalising.
    No mixup/copy_paste here: too much noise before the head has converged.
    """
    print(f"[Phase 1] Backbone frozen (freeze=10) — head warm-up")
    print(f"          Epochs: {PHASE1_EPOCHS}  |  LR: {PHASE1_LR0}  |  Batch: {PHASE1_BATCH}\n")

    results = model.train(
        data            = DATA_YAML,
        epochs          = PHASE1_EPOCHS,
        imgsz           = IMGSZ,
        batch           = PHASE1_BATCH,
        device          = DEVICE,
        freeze          = PHASE1_FREEZE,
        lr0             = PHASE1_LR0,
        lrf             = PHASE1_LRF,
        warmup_epochs   = 3,
        optimizer       = "AdamW",
        cos_lr          = True,
        amp             = True,
        cache           = False,
        workers         = 4,
        project         = PROJECT_NAME,
        name            = "phase1",
        exist_ok        = True,
        # Augmentation — light during warm-up
        mosaic          = 1.0,
        mixup           = 0.0,           # off in phase 1
        copy_paste      = 0.0,           # off in phase 1
        erasing         = 0.0,           # off in phase 1
        hsv_h           = 0.015,
        hsv_s           = 0.5,
        hsv_v           = 0.4,
        fliplr          = 0.5,
        # Regularisation
        weight_decay    = 2e-3,          # stronger than v1 (was 5e-4)
        dropout         = 0.1,           # head dropout
        label_smoothing = 0.0,
        patience        = 0,             # no early stopping in warm-up
        verbose         = True,
    )

    # Use results.save_dir (absolute path returned by ultralytics) instead of
    # reconstructing the path manually — avoids Windows slash resolution issues.
    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"

    if not best.exists():
        print(f"[WARN] best.pt not found at {best}")
        print(f"       Falling back to last.pt — this is normal when patience=0")
        best = last

    if not best.exists():
        raise FileNotFoundError(
            f"Neither best.pt nor last.pt found in {save_dir / 'weights'}.\n"
            "Check that Phase 1 completed at least one epoch successfully."
        )

    print(f"\n[Phase 1 Done] Weights: {best}\n")
    return str(best)


def train_phase2(phase1_weights: str) -> None:
    """
    Phase 2: Unfreeze all layers. Full regularisation stack enabled.

    Key additions vs v1:
      - mixup=0.15: blends two training images + labels. Forces the model
        to learn gradual feature boundaries rather than hard memorised edges.
      - copy_paste=0.2: pastes objects from one scene into another. Especially
        useful for accident detection where accident objects appear in varied
        backgrounds in CCTV footage.
      - erasing=0.3: randomly blacks out rectangular patches. Teaches the
        model to detect accidents even when partially occluded (realistic for
        CCTV where objects are often partially blocked).
      - weight_decay=2e-3: strong L2 penalty keeps weights small and prevents
        the model from memorising specific training images.
      - dropout=0.1: randomly drops 10% of head activations per forward pass.
      - Phase ends at epoch 25 — val mAP plateaued at epoch 20 in v1, so
        25 gives a 5-epoch buffer while avoiding the 20-epoch overfit tail.
    """
    print(f"[Phase 2] Full fine-tune — all layers unfrozen")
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
        warmup_epochs   = 3,
        optimizer       = "AdamW",
        cos_lr          = True,
        amp             = True,
        cache           = False,
        workers         = 4,
        project         = PROJECT_NAME,
        name            = "phase2",
        exist_ok        = True,
        # Augmentation — full stack to combat overfitting
        mosaic          = 1.0,
        close_mosaic    = 5,             # disable mosaic last 5 epochs
        mixup           = 0.15,          # NEW: was 0.0
        copy_paste      = 0.2,           # NEW: was 0.0
        erasing         = 0.3,           # NEW: was 0.0
        hsv_h           = 0.015,
        hsv_s           = 0.6,           # slightly boosted vs v1 (was 0.5)
        hsv_v           = 0.5,           # slightly boosted vs v1 (was 0.4)
        fliplr          = 0.5,
        degrees         = 5.0,           # mild rotation for CCTV angle variance
        translate       = 0.1,
        scale           = 0.5,
        # Regularisation
        weight_decay    = 2e-3,          # was 5e-4 — 4x stronger
        dropout         = 0.1,           # was 0.0
        label_smoothing = 0.1,
        # Early stopping — tighter than v1
        patience        = 10,            # was 15
        verbose         = True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n[Phase 2 Done] Final best weights: {best}")
    print("[YOLOv8s v2] Training complete.\n")

    metrics = results.results_dict
    print("── Final Metrics ──────────────────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<35} {v:.4f}")

    print("\n── What to expect vs v1 ───────────────────────────────────────")
    print("  val/box_loss gap should shrink from 0.84 → ~0.4–0.5")
    print("  val mAP@0.5 should be ≥ 0.88 (same or better than v1 test score)")
    print("  Share results.csv again to confirm the gap has closed.")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    check_prerequisites()

    model = YOLO(MODEL_WEIGHTS)
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"[Model] Loaded {MODEL_WEIGHTS}  |  Parameters: {n_params/1e6:.1f}M\n")

    phase1_weights = train_phase1(model)
    train_phase2(phase1_weights)


if __name__ == "__main__":
    main()
