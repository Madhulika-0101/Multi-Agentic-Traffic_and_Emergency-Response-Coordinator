"""
RT-DETR-L Fine-tuning for Accident Detection (v2 — collapse fix)
=================================================================
GPU:     NVIDIA RTX 4070 Laptop (8GB VRAM)
Dataset: ~3250 images

WHY THE PREVIOUS RUN COLLAPSED (F1=0.46, recall=0.49):
  1. Over-freezing: backbone + encoder = ~80% of RT-DETR-L frozen.
     Only the decoder (~20%) trained in phase 1 — not enough capacity
     to learn the accident domain from COCO pretraining.
  2. LR too high: 5e-4 is aggressive for a transformer. With only the
     decoder unfrozen, gradients had nowhere to go properly → instability.
  3. No linear warmup: transformers need a gradual LR ramp-up before
     cosine annealing kicks in, especially after domain shift.
  4. Mosaic=0.5 during phase 1: transformer decoders are sensitive to
     object scale — mosaic introduces unnatural scale variance early on.

FIXES APPLIED:
  Phase 1 (epochs 0-15):  Freeze BACKBONE ONLY (not encoder).
                           Encoder stays trainable → better feature adaptation.
                           lr0=1e-4 with warmup_epochs=5.
                           mosaic=0.0 during warmup.

  Phase 2 (epochs 15-65): Unfreeze everything.
                           lr0=5e-5 (conservative full fine-tune).
                           warmup_epochs=3, cosine LR, label smoothing.
                           mosaic=0.3 (light, not 0.5).

  System RAM Safety: Multi-threading restricted, cache=False, workers=4.
"""

import os

# ─── CRITICAL RAM SAVERS (Prevents Linux SIGKILL / 99% RAM usage) ──────────────
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch
from pathlib import Path

# Robust import for RT-DETR
try:
    from ultralytics import RTDETR
except ImportError:
    from ultralytics.models.rtdetr import RTDETR


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML = r"dataset/Accident detection model.v2i.yolov8/data.yaml"
MODEL_WEIGHTS = "rtdetr-l.pt"
PROJECT_NAME = "runs/detect/runs/rtdetrl_v2"
IMGSZ = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Phase 1 — backbone-only freeze, decoder + encoder train
PHASE1_EPOCHS = 15
PHASE1_LR0 = 1e-4
PHASE1_LRF = 0.1
PHASE1_WARMUP_EPOCHS = 5
PHASE1_WARMUP_BIAS = 0.1
PHASE1_BATCH = 6  # Increased for 8GB VRAM (was 4)

# Phase 2 — full fine-tune
PHASE2_EPOCHS = 50
PHASE2_LR0 = 5e-5
PHASE2_LRF = 0.01
PHASE2_WARMUP_EPOCHS = 3
PHASE2_WARMUP_BIAS = 0.05
PHASE2_BATCH = 6  # Increased for 8GB VRAM (was 4)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def check_prerequisites():
    print(f"\n{'=' * 65}")
    print("RT-DETR-L — Fine-tuning v2 (Collapse Fix + 4070 Optimized)")
    print(f"{'=' * 65}")

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[HARDWARE] GPU: {gpu}  |  VRAM: {vram:.1f} GB")
    else:
        print(
            "[WARN] CUDA not available — CPU training is extremely slow for RT-DETR-L"
        )

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(
            f"\nDataset not found at '{DATA_YAML}'.\n"
            "Check the path to your data.yaml file."
        )
    print(f"[DATA] Found: {DATA_YAML}\n")


def freeze_backbone_only(model: RTDETR) -> None:
    """
    Freeze ONLY the CNN backbone (HGNetv2/ResNet).
    The encoder (AIFI transformer) and decoder stay trainable.
    """
    frozen = 0
    trainable = 0
    for name, param in model.model.named_parameters():
        if name.startswith("backbone"):
            param.requires_grad = False
            frozen += param.numel()
        else:
            param.requires_grad = True
            trainable += param.numel()

    total = frozen + trainable
    print(
        f"[Freeze] Backbone frozen:   {frozen:>10,} params ({frozen / total * 100:.1f}%)"
    )
    print(
        f"[Freeze] Encoder+Decoder:   {trainable:>10,} params ({trainable / total * 100:.1f}%) — trainable"
    )


def unfreeze_all(model: RTDETR) -> None:
    """Unfreeze all parameters for full fine-tuning in phase 2."""
    for param in model.model.parameters():
        param.requires_grad = True
    total = sum(p.numel() for p in model.model.parameters())
    print(f"[Unfreeze] All {total:,} params now trainable")


def print_layer_summary(model: RTDETR) -> None:
    """Quick sanity check — shows which top-level blocks are frozen."""
    blocks = {}
    for name, param in model.model.named_parameters():
        top = name.split(".")[0]
        if top not in blocks:
            blocks[top] = {"frozen": 0, "trainable": 0}
        key = "frozen" if not param.requires_grad else "trainable"
        blocks[top][key] += param.numel()

    print("\n  Block               Frozen       Trainable")
    print("  " + "-" * 48)
    for block, counts in blocks.items():
        f = counts["frozen"]
        t = counts["trainable"]
        status = "FROZEN" if f > 0 and t == 0 else ("MIXED" if f > 0 else "trainable")
        print(f"  {block:<18}  {f:>10,}   {t:>12,}   {status}")
    print()


# ─── Training ─────────────────────────────────────────────────────────────────


def train_phase1(model: RTDETR) -> str:
    """
    Phase 1: Freeze backbone only. Encoder + decoder train freely.
    """
    print(f"\n[Phase 1] Backbone-only freeze — encoder + decoder train")
    print(
        f"          Epochs: {PHASE1_EPOCHS}  |  LR: {PHASE1_LR0}  |  Batch: {PHASE1_BATCH}"
    )
    print(f"          Warmup: {PHASE1_WARMUP_EPOCHS} epochs  |  Mosaic: OFF\n")

    freeze_backbone_only(model)
    print_layer_summary(model)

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
        cache=False,  # Prevents OS RAM crash
        deterministic=False,  # Faster cuDNN, prevents warnings
        workers=4,  # Safe CPU multi-processing
        project=PROJECT_NAME,
        name="phase1",
        exist_ok=True,
        mosaic=0.0,
        close_mosaic=0,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        fliplr=0.5,
        patience=0,
        weight_decay=5e-4,
        label_smoothing=0.0,
        verbose=True,
    )

    best_weights = Path(PROJECT_NAME) / "phase1" / "weights" / "best.pt"
    print(f"\n[Phase 1 Done] Best weights: {best_weights}\n")
    return str(best_weights)


def train_phase2(phase1_weights: str) -> None:
    """
    Phase 2: Unfreeze all. Very low LR to avoid destroying phase-1 gains.
    """
    print(f"[Phase 2] Full fine-tune — all layers unfrozen")
    print(
        f"          Epochs: {PHASE2_EPOCHS}  |  LR: {PHASE2_LR0}  |  Batch: {PHASE2_BATCH}"
    )
    print(f"          Warmup: {PHASE2_WARMUP_EPOCHS} epochs  |  Mosaic: 0.3\n")

    model = RTDETR(phase1_weights)
    unfreeze_all(model)
    print_layer_summary(model)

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
        cache=False,  # Prevents OS RAM crash
        deterministic=False,  # Faster cuDNN, prevents warnings
        workers=4,  # Safe CPU multi-processing
        project=PROJECT_NAME,
        name="phase2",
        exist_ok=True,
        mosaic=0.3,
        close_mosaic=10,
        mixup=0.05,
        copy_paste=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        fliplr=0.5,
        patience=20,
        weight_decay=5e-4,
        label_smoothing=0.05,
        verbose=True,
    )

    best = Path(PROJECT_NAME) / "phase2" / "weights" / "best.pt"
    print(f"\n[Phase 2 Done] Final best weights: {best}")
    print("[RT-DETR-L v2] Training complete.\n")

    metrics = results.results_dict
    print("── Final Metrics ──────────────────────────────────────────────")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<35} {v:.4f}")
        else:
            print(f"  {k:<35} {v}")

    print("\n── What to expect ─────────────────────────────────────────────")
    print("  mAP@0.5 should be ≥ 0.82 if training succeeded.")
    print("  If still below 0.60, check results.png for loss curves —")
    print("  flat box_loss in phase 1 means the decoder didn't converge.")


# ─── Main ─────────────────────────────────────────────────────────────────────


def main():
    check_prerequisites()

    model = RTDETR(MODEL_WEIGHTS)
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"[Model] Loaded {MODEL_WEIGHTS}  |  Parameters: {n_params / 1e6:.1f}M")
    print(f"[Note]  RT-DETR-L is a large model (~32M params).")
    print(f"        Expected training time: ~1h (phase1) + ~3h (phase2) on RTX 4070\n")

    phase1_weights = train_phase1(model)
    train_phase2(phase1_weights)


if __name__ == "__main__":
    main()
