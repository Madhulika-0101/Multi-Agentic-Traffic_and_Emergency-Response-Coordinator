"""
YOLOv11-nano Fine-tuning for Accident Detection (v2 — overfitting fix)
=======================================================================
GPU:     NVIDIA RTX 3050 Laptop (4GB VRAM)
Dataset: ~3250 images

WHY THE PREVIOUS RUN OVERFIT (gap = 0.57 by epoch 45):
  1. Val box loss hovered at ~1.95–2.00 while train loss fell 1.92 → 1.31.
     Gap of 0.57 confirmed — milder than YOLOv8s but still present.
  2. Val mAP@0.5 peaked at ~0.756 around epoch 23 and oscillated without
     improvement for 22 more epochs — those epochs were wasted.
  3. weight_decay=5e-4 too weak for a dataset of only 3250 images.
  4. mixup=0.1 and copy_paste=0.1 were set but too mild to fully
     counteract memorisation over 60 total epochs.
  5. Phase 2 ran 50 epochs — 27 epochs past the val mAP plateau.
  6. Early stopping on mAP oscillation never triggered (patience=15).

FIXES APPLIED:
  - weight_decay: 5e-4  → 2e-3        (4x stronger L2 regularisation)
  - dropout: 0.0 → 0.1                (head dropout)
  - mixup: 0.1 → 0.2                  (more aggressive blending)
  - copy_paste: 0.1 → 0.25            (stronger scene generalisation)
  - erasing: 0.0 → 0.3                (occlusion robustness, new)
  - Phase 2 epochs: 50 → 30           (val mAP peaked at epoch 23, 30 = safe ceiling)
  - patience: 15 → 10                 (tighter early stopping)
  - Phase 1 epochs: 10 → 12           (slightly longer warm-up)
  - close_mosaic: 10 → 5              (disable mosaic only last 5 epochs)

NOTE ON NANO vs V8s DIFFERENCES:
  - Nano can tolerate slightly stronger augmentation (mixup=0.2, copy_paste=0.25)
    because its smaller capacity means it needs more generalisation pressure.
  - Batch stays at 16 (nano is small enough to afford this on 4GB).
  - Phase 2 capped at 30 epochs (vs 25 for v8s) because nano converges
    slightly slower due to lower capacity.
"""

import torch
from pathlib import Path
from ultralytics import YOLO


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML     = "dataset/data.yaml"
MODEL_WEIGHTS = "yolo11n.pt"
PROJECT_NAME  = "runs/yolov11n_v2"
IMGSZ         = 640
DEVICE        = 0 if torch.cuda.is_available() else "cpu"

# Phase 1 — backbone frozen, head warm-up
PHASE1_EPOCHS  = 12          # was 10
PHASE1_LR0     = 1e-3
PHASE1_LRF     = 0.1
PHASE1_FREEZE  = 9           # YOLOv11n backbone has ~9 major blocks
PHASE1_BATCH   = 16

# Phase 2 — full fine-tune with strong regularisation
PHASE2_EPOCHS  = 30          # was 50 — val mAP plateaued at epoch 23 last run
PHASE2_LR0     = 1e-4
PHASE2_LRF     = 0.01
PHASE2_BATCH   = 16


# ─── Helpers ──────────────────────────────────────────────────────────────────

def check_prerequisites():
    print(f"\n{'='*62}")
    print("YOLOv11-nano — Fine-tuning v2 (overfitting fix)")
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
    print(f"  mixup        : 0.1   → 0.2    (stronger blending)")
    print(f"  copy_paste   : 0.1   → 0.25   (stronger scene generalisation)")
    print(f"  erasing      : 0.0   → 0.3    (occlusion robustness, new)")
    print(f"  phase2 epochs: 50    → 30     (stops before overfit tail)\n")


# ─── Training ─────────────────────────────────────────────────────────────────

def train_phase1(model: YOLO) -> str:
    """
    Phase 1: Freeze backbone (first 9 layers), train head only.
    YOLOv11n is shallower than v8s so freeze=9 covers its backbone.
    Augmentation kept light — heavy augmentation before head convergence
    adds noise and slows down the initial domain adaptation.
    """
    print(f"[Phase 1] Backbone frozen (freeze=9) — head warm-up")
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
        weight_decay    = 2e-3,          # was 5e-4
        dropout         = 0.1,           # was 0.0
        label_smoothing = 0.0,
        patience        = 0,
        verbose         = True,
    )

    # Use results.save_dir (absolute path returned by ultralytics) to avoid
    # Windows forward/backslash path resolution issues.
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
    Phase 2: Unfreeze all. Full regularisation + stronger augmentation.

    Why nano gets stronger augmentation than v8s:
      - Nano has ~2.6M params vs v8s's ~11M. Fewer parameters = less
        memorisation capacity, but also less generalisation from data alone.
      - Stronger mixup (0.2) and copy_paste (0.25) compensate by making
        every training sample harder to memorise.
      - erasing=0.3 is especially valuable for CCTV accident detection:
        vehicles and accident zones are often partially occluded by other
        vehicles, road infrastructure, or camera angle — erasing simulates this.

    Why 30 epochs (not 50):
      - v1 val mAP plateaued at epoch 23. 30 gives a 7-epoch buffer for the
        cosine LR to decay cleanly without pushing into the overfit region.
      - patience=10 will catch early convergence if the model peaks before 30.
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
        # Augmentation — stronger than v8s to compensate small capacity
        mosaic          = 1.0,
        close_mosaic    = 5,             # was 10 — disable mosaic only last 5 epochs
        mixup           = 0.2,           # was 0.1
        copy_paste      = 0.25,          # was 0.1
        erasing         = 0.3,           # NEW: was 0.0
        hsv_h           = 0.015,
        hsv_s           = 0.6,           # boosted vs v1
        hsv_v           = 0.5,           # boosted vs v1
        fliplr          = 0.5,
        degrees         = 5.0,           # mild rotation
        translate       = 0.1,
        scale           = 0.5,
        # Regularisation
        weight_decay    = 2e-3,          # was 5e-4
        dropout         = 0.1,           # was 0.0
        label_smoothing = 0.1,
        # Early stopping
        patience        = 10,            # was 15
        verbose         = True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n[Phase 2 Done] Final best weights: {best}")
    print("[YOLOv11n v2] Training complete.\n")

    metrics = results.results_dict
    print("── Final Metrics ──────────────────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<35} {v:.4f}")

    print("\n── What to expect vs v1 ───────────────────────────────────────")
    print("  val/box_loss gap should shrink from 0.57 → ~0.3–0.4")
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
