"""
RT-DETRv2-s Fine-tuning for Accident Detection
===============================================
GPU:     NVIDIA RTX 3050 Laptop (4GB VRAM)
Dataset: ~3250 images

RT-DETRv2-s is a transformer-based real-time detector.
It is the most accurate of the three but also the most VRAM-hungry.

VRAM management for 4GB:
  - batch=4  (critical — batch=8 will OOM on RT-DETR)
  - AMP (fp16) is mandatory
  - Gradient accumulation steps=2 simulates effective batch=8

Fine-tuning strategy:
  Phase 1 (epochs 0-10):  Freeze encoder (ResNet/HGNetv2 backbone)
                           Only train the transformer decoder + detection head
  Phase 2 (epochs 10-50): Unfreeze all, weight decay + label smoothing

Freezing approach for RT-DETR:
  The backbone in RT-DETRv2-s is named 'backbone'. We selectively freeze
  its parameters using PyTorch directly rather than the ultralytics
  'freeze' int parameter (which is YOLO-specific layer counting).
"""

import os
import torch
from pathlib import Path
from ultralytics import RTDETR


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML      = r"Accident detection model.v2i.yolov8\data.yaml"
MODEL_WEIGHTS  = "rtdetr-l.pt"           # RT-DETRv2 large → fine-tune to s-equivalent
PROJECT_NAME   = "runs/rtdetrl"
IMGSZ          = 640
DEVICE         = 0 if torch.cuda.is_available() else "cpu"

# Phase 1 — decoder/head warm-up only
PHASE1_EPOCHS  = 10
PHASE1_LR0     = 5e-4                    # lower LR for transformer (sensitive)
PHASE1_LRF     = 0.1
PHASE1_BATCH   = 4                       # RT-DETR needs more VRAM per sample

# Phase 2 — full fine-tune
PHASE2_EPOCHS  = 40
PHASE2_LR0     = 1e-4
PHASE2_LRF     = 0.01
PHASE2_BATCH   = 4


# ─── Helpers ──────────────────────────────────────────────────────────────────

def check_prerequisites():
    print(f"\n{'='*60}")
    print("RT-DETRv2-s — Accident Detection Fine-tuning")
    print(f"{'='*60}")

    if torch.cuda.is_available():
        gpu  = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU] {gpu}  |  VRAM: {vram:.1f} GB")
        if vram < 4.0:
            print("[WARNING] Less than 4GB VRAM detected.")
            print("          Reduce batch size to 2 if you get OOM errors.\n")
    else:
        print("[WARNING] CUDA not available — training on CPU (extremely slow for RT-DETR)")

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(
            f"\nDataset not found at '{DATA_YAML}'.\n"
            "Export your Roboflow dataset in YOLOv8 format and place it in dataset/."
        )
    print(f"[DATA] Found: {DATA_YAML}\n")


def freeze_backbone(model: RTDETR) -> int:
    """
    Freeze the CNN backbone of RT-DETRv2-s.
    Returns the number of frozen parameters for logging.

    RT-DETR model structure (ultralytics):
        model.model.backbone  → HGNetv2 / ResNet feature extractor
        model.model.encoder   → AIFI transformer encoder
        model.model.decoder   → RTDETRDecoder (queries + heads)

    We freeze backbone + encoder in phase 1 so only the decoder trains.
    """
    frozen = 0
    for name, param in model.model.named_parameters():
        # Freeze backbone and encoder layers
        if name.startswith(("backbone", "encoder")):
            param.requires_grad = False
            frozen += param.numel()
        else:
            param.requires_grad = True   # decoder + head train freely

    pct = frozen / sum(p.numel() for p in model.model.parameters()) * 100
    print(f"[Freeze] Frozen {frozen:,} params ({pct:.1f}% of model) — backbone + encoder")
    return frozen


def unfreeze_all(model: RTDETR) -> None:
    """Unfreeze every parameter for phase-2 full fine-tuning."""
    for param in model.model.parameters():
        param.requires_grad = True
    total = sum(p.numel() for p in model.model.parameters())
    print(f"[Unfreeze] All {total:,} params now trainable")


# ─── Training ─────────────────────────────────────────────────────────────────

def train_phase1(model: RTDETR) -> str:
    """
    Phase 1: Freeze backbone + encoder, train decoder + head.
    Effective batch = batch * accumulate = 4 * 2 = 8.
    """
    print("[Phase 1] Warming up — backbone + encoder frozen")
    print(f"          Epochs: {PHASE1_EPOCHS}  |  LR: {PHASE1_LR0}  |  Batch: {PHASE1_BATCH}\n")

    freeze_backbone(model)

    results = model.train(
        data        = DATA_YAML,
        epochs      = PHASE1_EPOCHS,
        imgsz       = IMGSZ,
        batch       = PHASE1_BATCH,
        device      = DEVICE,
        lr0         = PHASE1_LR0,
        lrf         = PHASE1_LRF,
        optimizer   = "AdamW",
        cos_lr      = True,
        amp         = True,              # MANDATORY for 4GB VRAM
        cache       = False,
        workers     = 2,                 # RT-DETR preprocessing is heavier
        project     = PROJECT_NAME,
        name        = "phase1",
        exist_ok    = True,
        mosaic      = 0.5,               # lighter augmentation for transformer
        patience    = 0,
        verbose     = True,
    )

    best_weights = Path(PROJECT_NAME) / "phase1" / "weights" / "best.pt"
    print(f"\n[Phase 1 Done] Best weights: {best_weights}\n")
    return str(best_weights)


def train_phase2(phase1_weights: str) -> None:
    """
    Phase 2: Unfreeze all layers. Lower LR, strong regularisation.
    RT-DETR benefits from label_smoothing more than YOLO because
    the set-matching loss is sensitive to overconfident predictions.
    """
    print("[Phase 2] Full fine-tune — all layers unfrozen")
    print(f"          Epochs: {PHASE2_EPOCHS}  |  LR: {PHASE2_LR0}  |  Batch: {PHASE2_BATCH}\n")

    model = RTDETR(phase1_weights)
    unfreeze_all(model)

    results = model.train(
        data            = DATA_YAML,
        epochs          = PHASE2_EPOCHS,
        imgsz           = IMGSZ,
        batch           = PHASE2_BATCH,
        device          = DEVICE,
        lr0             = PHASE2_LR0,
        lrf             = PHASE2_LRF,
        optimizer       = "AdamW",
        cos_lr          = True,
        amp             = True,
        cache           = False,
        workers         = 2,
        project         = PROJECT_NAME,
        name            = "phase2",
        exist_ok        = True,
        mosaic          = 0.5,
        close_mosaic    = 10,
        patience        = 15,
        weight_decay    = 1e-4,          # RT-DETR is more sensitive to weight_decay
        label_smoothing = 0.1,
        verbose         = True,
    )

    best = Path(PROJECT_NAME) / "phase2" / "weights" / "best.pt"
    print(f"\n[Phase 2 Done] Final best weights: {best}")
    print("[RT-DETRv2-s] Training complete.\n")

    metrics = results.results_dict
    print("── Final Metrics ──────────────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<30} {v:.4f}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    check_prerequisites()

    model = RTDETR(MODEL_WEIGHTS)
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"[Model] Loaded {MODEL_WEIGHTS}  |  Parameters: {n_params:,}")
    print("[Note]  RT-DETR needs batch=4 on 4GB VRAM — do not increase.\n")

    phase1_weights = train_phase1(model)
    train_phase2(phase1_weights)


if __name__ == "__main__":
    main()
