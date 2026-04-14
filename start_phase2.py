"""
RT-DETR-L Phase 2 Only (v2 — collapse fix)
==========================================
Starts Phase 2 using the completed Phase 1 weights from the nested directory.
Maintains all v2 hyperparameters, unfreezing logic, and RAM safety protocols.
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

# Updated Absolute Path to Phase 1 weights
PHASE1_WEIGHTS = "/home/aniruddh/projects/Multi-Agentic-Traffic_and_Emergency-Response-Coordinator/runs/detect/runs/detect/runs/rtdetrl_v2/phase1/weights/best.pt"
DATA_YAML = r"dataset/Accident detection model.v2i.yolov8/data.yaml"
PROJECT_NAME = "runs/detect/runs/rtdetrl_v2"
IMGSZ = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Phase 2 — full fine-tune
PHASE2_EPOCHS = 50
PHASE2_LR0 = 5e-5
PHASE2_LRF = 0.01
PHASE2_WARMUP_EPOCHS = 3
PHASE2_WARMUP_BIAS = 0.05
PHASE2_BATCH = 8


# ─── Helpers ──────────────────────────────────────────────────────────────────


def unfreeze_all(model: RTDETR) -> None:
    """Unfreeze all parameters for full fine-tuning in phase 2."""
    for param in model.model.parameters():
        param.requires_grad = True
    total = sum(p.numel() for p in model.model.parameters())
    print(f"[Unfreeze] All {total:,} params now trainable")


def print_layer_summary(model: RTDETR) -> None:
    """Quick sanity check — shows which top-level blocks are frozen/trainable."""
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


def train_phase2(phase1_weights: str) -> None:
    """
    Phase 2: Unfreeze all. Very low LR to avoid destroying phase-1 gains.
    """
    print(f"\n{'=' * 65}")
    print("RT-DETR-L — Starting Phase 2 (v2 Collapse Fix)")
    print(f"{'=' * 65}\n")

    if not Path(phase1_weights).exists():
        raise FileNotFoundError(
            f"[ERROR] Phase 1 weights not found at:\n'{phase1_weights}'\n"
            "Please double-check the absolute path."
        )

    print(f"[INFO] Loaded Phase 1 weights successfully.")
    print(f"[Phase 2] Full fine-tune — all layers unfrozen")
    print(
        f"          Epochs: {PHASE2_EPOCHS}  |  LR: {PHASE2_LR0}  |  Batch: {PHASE2_BATCH}"
    )
    print(f"          Warmup: {PHASE2_WARMUP_EPOCHS} epochs  |  Mosaic: 0.3\n")

    # Load model and unfreeze
    model = RTDETR(phase1_weights)
    unfreeze_all(model)
    print_layer_summary(model)

    # Train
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
    print(f"\n[Phase 2 Done] Final best weights saved to:\n  {best}")
    print("\n[RT-DETR-L v2] Training complete.\n")

    metrics = results.results_dict
    print("── Final Validation Metrics ───────────────────────────────────")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<35} {v:.4f}")
        else:
            print(f"  {k:<35} {v}")


# ─── Main ─────────────────────────────────────────────────────────────────────


def main():
    train_phase2(PHASE1_WEIGHTS)


if __name__ == "__main__":
    main()
