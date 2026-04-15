"""
RT-DETR-L Fine-tuning for Accident Detection (v3 — convergence fix)
====================================================================
GPU:     NVIDIA RTX 3050 Laptop (4GB VRAM)
Dataset: ~3250 images

WHAT v2 ACHIEVED:
  mAP@0.5=0.717  mAP@0.5:0.95=0.357  P=0.725  R=0.652  F1=0.687
  Target was ≥ 0.82 mAP@0.5 — did not reach it.

WHY v2 FELL SHORT (diagnosed from results.png + test metrics):
  1. Phase transition crash (epoch 15): Unfreezing the backbone with only
     warmup_epochs=3 in phase 2 caused precision and recall to drop to
     near 0 for ~5-8 epochs. These were wasted training epochs spent
     recovering rather than learning. Fix: extend phase 2 warmup to 8
     epochs so the backbone weights destabilise gradually, not abruptly.

  2. val/giou_loss and val/l1_loss diverged from training losses after
     epoch ~20, signalling mild overfitting. The model ran out of
     augmentation diversity before converging. Fix: increase copy_paste
     to 0.1 (directly adds more accident instances in varied positions)
     and raise dropout implicitly via increased weight_decay.

  3. Phase 2 only ran 50 epochs but val/mAP@0.5 was still trending
     upward slowly at the end — it hadn't plateaued. The model needed
     more runway. Fix: extend phase 2 to 75 epochs with patience=30.

  4. 29% false negative rate (59/204 accidents missed) — the model is
     too conservative. Root cause: too few hard negative examples during
     training (background FP rate was literally 0%). Fix: add auto
     augmentation + increase hsv_s/v to force more scene diversity.

  5. mAP@0.5:0.95 = 0.357 is low — boxes are loose. Fix: increase
     phase 1 epochs to 22 so the encoder/decoder learn tighter
     localization before the backbone is unfrozen.

FIXES APPLIED IN v3:
  Phase 1 (epochs 0-22):  Same as v2 (backbone frozen, encoder+decoder
                           train) but longer — 22 epochs instead of 15.
                           This gives the localization heads more time
                           to converge before the risky backbone unfreeze.
                           lr0=1e-4, warmup_epochs=5, mosaic=0.0.

  Phase 2 (epochs 0-75):  warmup_epochs=8 (was 3) — smooths transition.
                           lr0=4e-5 (slightly lower than 5e-5 to be safe
                           with 8 epoch warmup).
                           epochs=75 (was 50) — more runway to converge.
                           copy_paste=0.1 — targets false negative rate.
                           mosaic=0.3, close_mosaic=15 (was 10).
                           patience=30 (was 20).
                           weight_decay=8e-4 (was 5e-4) — fights overfit.

  Throughout: batch=4, AMP mandatory, AdamW, cosine LR.
"""

import torch
from pathlib import Path
from ultralytics import RTDETR


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML     = r"dataset\data.yaml"
MODEL_WEIGHTS = "rtdetr-l.pt"
PROJECT_NAME  = "runs/rtdetrl_v3"
IMGSZ         = 640
DEVICE        = 0 if torch.cuda.is_available() else "cpu"

# Phase 1 — backbone-only freeze, encoder + decoder train
# Longer than v2 (22 vs 15 epochs) to improve localization before unfreeze
PHASE1_EPOCHS        = 22
PHASE1_LR0           = 1e-4
PHASE1_LRF           = 0.1
PHASE1_WARMUP_EPOCHS = 5
PHASE1_WARMUP_BIAS   = 0.1
PHASE1_BATCH         = 4

# Phase 2 — full fine-tune
# Key changes: longer warmup (8), more epochs (75), copy_paste, higher weight_decay
PHASE2_EPOCHS        = 75          # was 50 — model hadn't converged yet
PHASE2_LR0           = 4e-5        # slightly lower than v2's 5e-5 for safer unfreeze
PHASE2_LRF           = 0.01
PHASE2_WARMUP_EPOCHS = 8           # was 3 — CRITICAL fix for phase transition crash
PHASE2_WARMUP_BIAS   = 0.05
PHASE2_BATCH         = 4


# ─── Helpers ──────────────────────────────────────────────────────────────────

def check_prerequisites():
    print(f"\n{'='*62}")
    print("RT-DETR-L — Fine-tuning v3 (convergence fix)")
    print(f"{'='*62}")
    print("Key changes from v2:")
    print("  • Phase 1: 22 epochs (was 15) — better localization pre-unfreeze")
    print("  • Phase 2: warmup=8 epochs (was 3) — fixes transition crash")
    print("  • Phase 2: 75 epochs (was 50) — more runway to converge")
    print("  • copy_paste=0.1 — targets 29% false negative rate")
    print("  • weight_decay=8e-4 (was 5e-4) — reduces mild overfitting")
    print()

    if torch.cuda.is_available():
        gpu  = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU]  {gpu}  |  VRAM: {vram:.1f} GB")
    else:
        print("[WARN] CUDA not available — CPU training is extremely slow for RT-DETR-L")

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

    Rationale (unchanged from v2):
      - Encoder learns multi-scale feature fusion — critical for accident
        scenes which differ significantly from COCO in scale and context.
      - Decoder alone (~20% of params) cannot shift the decision boundary
        enough. Encoder+Decoder (~60%) can.
      - Backbone preserves low-level edge/texture features from
        ImageNet/COCO pretraining — these transfer well across domains.

    v3 note: We run this phase for 22 epochs (vs 15 in v2) to give the
    encoder and decoder heads more time to tighten bounding box
    localization before the disruptive backbone unfreeze.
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
    print(f"[Freeze] Backbone frozen:   {frozen:>10,} params ({frozen/total*100:.1f}%)")
    print(f"[Freeze] Encoder+Decoder:   {trainable:>10,} params ({trainable/total*100:.1f}%) — trainable")


def unfreeze_all(model: RTDETR) -> None:
    """
    Unfreeze all parameters for full fine-tuning in phase 2.

    v3 note: We pair this with warmup_epochs=8 (vs 3 in v2) so the
    backbone weights destabilise gradually. In v2, precision and recall
    crashed to ~0 for ~5-8 epochs after unfreeze because the 3-epoch
    warmup was too abrupt. The 8-epoch warmup prevents this.
    """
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
    print("  " + "-"*48)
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

    Changes from v2:
      - epochs = 22 (was 15)
        Reason: val/l1_loss in v2 was still descending at epoch 15 when
        the phase ended. Cutting it off early left the localization heads
        under-converged, contributing to mAP@0.5:0.95 = 0.357 (loose
        boxes). 22 epochs gives them time to tighten up.
      - Everything else identical to v2 (lr0=1e-4, warmup=5, mosaic=0.0)
    """
    print(f"\n[Phase 1] Backbone-only freeze — encoder + decoder train")
    print(f"          Epochs: {PHASE1_EPOCHS}  |  LR: {PHASE1_LR0}  |  Batch: {PHASE1_BATCH}")
    print(f"          Warmup: {PHASE1_WARMUP_EPOCHS} epochs  |  Mosaic: OFF")
    print(f"          [v3 change] +7 epochs vs v2 for better localization\n")

    freeze_backbone_only(model)
    print_layer_summary(model)

    results = model.train(
        data             = DATA_YAML,
        epochs           = PHASE1_EPOCHS,
        imgsz            = IMGSZ,
        batch            = PHASE1_BATCH,
        device           = DEVICE,
        lr0              = PHASE1_LR0,
        lrf              = PHASE1_LRF,
        warmup_epochs    = PHASE1_WARMUP_EPOCHS,
        warmup_bias_lr   = PHASE1_WARMUP_BIAS,
        optimizer        = "AdamW",
        cos_lr           = True,
        amp              = True,
        cache            = False,
        workers          = 2,
        project          = PROJECT_NAME,
        name             = "phase1",
        exist_ok         = True,
        mosaic           = 0.0,      # no mosaic — let decoder adapt cleanly
        close_mosaic     = 0,
        mixup            = 0.0,
        copy_paste       = 0.0,
        hsv_h            = 0.015,    # mild colour jitter only
        hsv_s            = 0.4,
        hsv_v            = 0.3,
        fliplr           = 0.5,
        patience         = 0,        # no early stopping in phase 1
        weight_decay     = 5e-4,
        label_smoothing  = 0.0,      # no smoothing in phase 1
        verbose          = True,
    )

    best_weights = Path(PROJECT_NAME) / "phase1" / "weights" / "best.pt"
    print(f"\n[Phase 1 Done] Best weights: {best_weights}\n")
    return str(best_weights)


def train_phase2(phase1_weights: str) -> None:
    """
    Phase 2: Unfreeze all. Full fine-tune with extended schedule.

    Changes from v2:
      - warmup_epochs = 8 (was 3)
        CRITICAL FIX: In v2, precision and recall crashed to ~0 for ~5-8
        epochs right after the backbone was unfrozen. This was caused by
        the abrupt LR jump at epoch 15. With 8 warmup epochs the LR rises
        from near-zero gradually, giving the backbone time to adapt
        without destabilising the already-trained encoder/decoder.

      - epochs = 75 (was 50)
        In v2, val/mAP@0.5 was still slowly trending upward at epoch 40
        (the end of training). The model hadn't reached its ceiling.
        75 epochs with patience=30 gives it the runway to converge.

      - lr0 = 4e-5 (was 5e-5)
        Slightly lower to compensate for the longer warmup. The peak LR
        after warmup will be comparable to v2 but reached more gradually.

      - copy_paste = 0.1 (was 0.0)
        Directly addresses the 29% false negative rate. copy_paste pastes
        accident object crops into new backgrounds, creating more varied
        accident instances for the decoder to learn from. This is the
        most targeted fix for the recall gap (R=0.652 in v2).

      - weight_decay = 8e-4 (was 5e-4)
        Mild increase to fight the val/giou divergence (overfitting signal
        seen in v2 after epoch 20).

      - close_mosaic = 15 (was 10)
        Disable mosaic for the final 15 epochs (not 10) so the model
        stabilises on clean images before evaluation.

      - patience = 30 (was 20)
        With 75 epochs and a slow-converging transformer, 20 was too
        trigger-happy. 30 gives it enough time to climb out of plateaus.
    """
    print(f"[Phase 2] Full fine-tune — all layers unfrozen")
    print(f"          Epochs: {PHASE2_EPOCHS}  |  LR: {PHASE2_LR0}  |  Batch: {PHASE2_BATCH}")
    print(f"          Warmup: {PHASE2_WARMUP_EPOCHS} epochs  |  Mosaic: 0.3")
    print(f"          [v3 changes] warmup 3→8, epochs 50→75, copy_paste=0.1,")
    print(f"                       weight_decay 5e-4→8e-4, close_mosaic 10→15\n")

    model = RTDETR(phase1_weights)
    unfreeze_all(model)
    print_layer_summary(model)

    results = model.train(
        data             = DATA_YAML,
        epochs           = PHASE2_EPOCHS,
        imgsz            = IMGSZ,
        batch            = PHASE2_BATCH,
        device           = DEVICE,
        lr0              = PHASE2_LR0,
        lrf              = PHASE2_LRF,
        warmup_epochs    = PHASE2_WARMUP_EPOCHS,
        warmup_bias_lr   = PHASE2_WARMUP_BIAS,
        optimizer        = "AdamW",
        cos_lr           = True,
        amp              = True,
        cache            = False,
        workers          = 2,
        project          = PROJECT_NAME,
        name             = "phase2",
        exist_ok         = True,
        mosaic           = 0.3,      # light mosaic for generalisation
        close_mosaic     = 15,       # was 10 — more stable final epochs
        mixup            = 0.05,     # very mild mixup
        copy_paste       = 0.1,      # NEW: targets 29% FN rate — more accident variety
        hsv_h            = 0.015,
        hsv_s            = 0.5,
        hsv_v            = 0.4,
        fliplr           = 0.5,
        patience         = 30,       # was 20 — transformer needs more time
        weight_decay     = 8e-4,     # was 5e-4 — fights val/giou divergence
        label_smoothing  = 0.05,     # unchanged — RT-DETR is sensitive to this
        verbose          = True,
    )

    best = Path(PROJECT_NAME) / "phase2" / "weights" / "best.pt"
    print(f"\n[Phase 2 Done] Final best weights: {best}")
    print("[RT-DETR-L v3] Training complete.\n")

    metrics = results.results_dict
    print("── Final Metrics ──────────────────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<35} {v:.4f}")

    print("\n── What to expect ─────────────────────────────────────────────")
    print("  v2 baseline: mAP@0.5=0.717  P=0.725  R=0.652  F1=0.687")
    print("  v3 target:   mAP@0.5≥0.80  P≥0.75   R≥0.72   F1≥0.73")
    print()
    print("  Diagnostic checks:")
    print("  1. results.png — no precision/recall crash at phase boundary")
    print("     (was crashing to ~0 in v2 around epoch 15-20)")
    print("  2. val/giou_loss should track train/giou_loss more closely")
    print("     (in v2 they diverged after epoch 20 — sign of overfitting)")
    print("  3. If mAP@0.5 still below 0.75, the dataset likely needs")
    print("     more annotation diversity — consider re-labelling or")
    print("     adding ~500 hard negative images (near-miss scenes).")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    check_prerequisites()

    model = RTDETR(MODEL_WEIGHTS)
    n_params = sum(p.numel() for p in model.model.parameters())
    print(f"[Model] Loaded {MODEL_WEIGHTS}  |  Parameters: {n_params/1e6:.1f}M")
    print(f"[Note]  RT-DETR-L is large — batch=4 + AMP is mandatory on 4GB VRAM.")
    print(f"        Expected training time: ~3.5h (phase1) + ~12h (phase2) on RTX 3050")
    print(f"        Total: ~15-16h. Consider running overnight.\n")

    phase1_weights = train_phase1(model)
    train_phase2(phase1_weights)


if __name__ == "__main__":
    main()
