"""
Custom CNN — Accident Detection from Scratch  (v3 — overfitting fix)
=====================================================================
GPU:     NVIDIA RTX 3050 Laptop (4GB VRAM)
Dataset: ~3250 images  |  Task: Binary classification (accident / no-accident)

WHY v2 OVERFIT (diagnosed from phase2_loss_curve.png):
  1. Val loss was wildly unstable — spiked to 0.87 at epoch 12, oscillated
     0.58–0.75 for the rest of training. Train loss fell smoothly 0.62→0.52.
     That divergence = textbook overfitting.
  2. Loss gap had 2 red bars (>0.15) and persistent orange from epoch 9 onward.
  3. Model too large: 1.21M params on ~2275 training images — enough capacity
     to memorise individual images rather than learn accident features.
  4. WeightedRandomSampler at full 1:1 rebalance pushed the boundary so
     aggressively that 48% of val no_accident images were misclassified.
  5. CosineAnnealing decayed LR blindly — large early steps caused the
     epoch-12 spike before the model was stable enough to handle them.
  6. MixUp + CutMix applied together per batch added too much noise too early.

FIXES APPLIED (v3):
  ┌──────────────────────────┬───────────────┬────────────────────────────────┐
  │ What                     │ v2            │ v3                             │
  ├──────────────────────────┼───────────────┼────────────────────────────────┤
  │ Architecture channels    │ 32-64-128-256 │ 16-32-64-128 (4x fewer params)│
  │ Parameters               │ ~1.21M        │ ~0.31M (right-sized for data)  │
  │ Dropout                  │ 0.5 / 0.3     │ 0.4 / 0.2                      │
  │ weight_decay             │ 2e-3          │ 3e-3 (stronger L2)             │
  │ Phase 2 LR               │ 1e-4          │ 5e-5 (no epoch-12 spike)       │
  │ LR scheduler             │ CosineAnneal  │ ReduceLROnPlateau (adaptive)   │
  │ MixUp + CutMix           │ both per batch│ mutually exclusive 40%/20%     │
  │ MixUp alpha              │ 0.2           │ 0.15 (less aggressive)         │
  │ Sampler                  │ full 1:1      │ soft 2:1 (less boundary push)  │
  │ Phase 1 epochs           │ 12            │ 15 (longer warm-up)            │
  │ Phase 2 epochs           │ 30            │ 40 (more budget with stable LR)│
  │ Early stopping patience  │ 10            │ 8 (stops before memorisation)  │
  │ Gradient clipping        │ 1.0           │ 0.5 (prevent destabilising steps│
  └──────────────────────────┴───────────────┴────────────────────────────────┘

PRIMARY FIX — Why reducing model size matters most:
  1.21M params / 2275 images = model CAN memorise the dataset → it will.
  0.31M params / 2275 images = model CANNOT memorise → forced to generalise.
  All other fixes are secondary stabilisers on top of this core change.
"""

import csv
import time
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
import numpy as np
from PIL import Image
import yaml


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_YAML    = "dataset/data.yaml"
TRAIN_DIR    = "dataset/train/images"
VAL_DIR      = "dataset/valid/images"
TEST_DIR     = "dataset/test/images"
PROJECT_NAME = Path("runs/cnn_scratch_v3")
IMGSZ        = 224
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Phase 1 — freeze blocks 1-3, warm up block 4 + head
PHASE1_EPOCHS = 15           # was 12
PHASE1_LR0    = 5e-4         # was 1e-3
PHASE1_BATCH  = 32

# Phase 2 — full fine-tune
PHASE2_EPOCHS = 40           # was 30
PHASE2_LR0    = 5e-5         # was 1e-4
PHASE2_BATCH  = 32

# Regularisation
WEIGHT_DECAY    = 3e-3       # was 2e-3
DROPOUT_HIGH    = 0.4        # was 0.5
DROPOUT_LOW     = 0.2        # was 0.3
LABEL_SMOOTHING = 0.1
PATIENCE        = 8          # was 10

# Augmentation
MIXUP_ALPHA  = 0.15          # was 0.2
CUTMIX_ALPHA = 1.0
ERASING_PROB = 0.3

# Soft class weighting (2:1 accident:no_accident instead of full 1:1 rebalance)
SAMPLER_ACCIDENT_WEIGHT    = 2.0
SAMPLER_NO_ACCIDENT_WEIGHT = 1.0


# ─── Dataset ──────────────────────────────────────────────────────────────────

def load_data_yaml(yaml_path: str) -> dict:
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    data = {
        "train": Path(TRAIN_DIR),
        "val":   Path(VAL_DIR),
        "test":  Path(TEST_DIR),
        "names": cfg.get("names", ["no_accident", "accident"]),
        "nc":    cfg.get("nc", 2),
    }

    print(f"[data.yaml] Split directories:")
    for split in ("train", "val", "test"):
        exists = "✓" if data[split].exists() else "✗ NOT FOUND"
        print(f"  {split:<5} → {data[split].resolve()}  {exists}")

    missing = [s for s in ("train", "val", "test") if not data[s].exists()]
    if missing:
        raise FileNotFoundError(
            f"Could not find: {[str(data[s]) for s in missing]}\n"
            f"Update TRAIN_DIR / VAL_DIR / TEST_DIR at the top of this script."
        )
    return data


def image_has_accident(img_path: Path) -> int:
    label_path = img_path.parent.parent / "labels" / img_path.with_suffix(".txt").name
    if not label_path.exists():
        return 0
    return 1 if label_path.stat().st_size > 0 else 0


class AccidentDataset(Dataset):
    EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, img_dir: Path, transform=None):
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        img_dir = Path(img_dir)
        if not img_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {img_dir}")

        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() in self.EXTS:
                self.samples.append((p, image_has_accident(p)))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found in {img_dir}")

        n_acc   = sum(1 for _, l in self.samples if l == 1)
        n_noacc = len(self.samples) - n_acc
        print(f"  {img_dir.parent.name}/{img_dir.name}: "
              f"{len(self.samples)} images  "
              f"(accident={n_acc}, no_accident={n_noacc})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)

    def get_labels(self) -> list[int]:
        return [l for _, l in self.samples]


def make_soft_sampler(dataset: AccidentDataset) -> WeightedRandomSampler:
    """
    Soft 2:1 weighted sampler (v3 fix).

    v2 used full 1/count weighting → true 1:1 rebalance → model saw accidents
    ~2.5x more than natural frequency → boundary pushed hard toward 'accident'
    → 48% FPR on no_accident val images.

    v3 uses 2:1 (accident seen twice as often as no_accident, not fully equalised).
    This preserves some natural class frequency signal while still compensating
    for imbalance — the model learns to be selective, not just alarm-happy.
    """
    labels = dataset.get_labels()
    weight_map = {1: SAMPLER_ACCIDENT_WEIGHT, 0: SAMPLER_NO_ACCIDENT_WEIGHT}
    sample_weights = [weight_map[l] for l in labels]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights),
                                 replacement=True)


# ─── Augmentation ─────────────────────────────────────────────────────────────

def get_phase1_transforms():
    return transforms.Compose([
        transforms.Resize((IMGSZ, IMGSZ)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.4, saturation=0.5, hue=0.015),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_phase2_transforms():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMGSZ, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.ColorJitter(brightness=0.5, saturation=0.6, hue=0.015),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=ERASING_PROB, scale=(0.02, 0.2)),
    ])


def get_val_transforms():
    return transforms.Compose([
        transforms.Resize((IMGSZ, IMGSZ)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ─── MixUp & CutMix ───────────────────────────────────────────────────────────

def mixup_batch(imgs: torch.Tensor, labels: torch.Tensor, alpha: float = 0.15):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    return lam * imgs + (1 - lam) * imgs[idx], lam * labels + (1 - lam) * labels[idx]


def cutmix_batch(imgs: torch.Tensor, labels: torch.Tensor, alpha: float = 1.0):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    _, _, H, W = imgs.shape
    cut_h = int(H * np.sqrt(1 - lam))
    cut_w = int(W * np.sqrt(1 - lam))
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1, x2 = max(0, cx - cut_w // 2), min(W, cx + cut_w // 2)
    y1, y2 = max(0, cy - cut_h // 2), min(H, cy + cut_h // 2)
    mixed = imgs.clone()
    mixed[:, :, y1:y2, x1:x2] = imgs[idx, :, y1:y2, x1:x2]
    area_ratio = (x2 - x1) * (y2 - y1) / (H * W)
    return mixed, (1 - area_ratio) * labels + area_ratio * labels[idx]


# ─── Model ────────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x):
        return self.block(x)


class AccidentCNN(nn.Module):
    """
    AccidentCNN v3 — capacity reduced to match dataset size.

    v2: 32-64-128-256 channels → 1.21M params → memorised 2275 training images
    v3: 16-32-64-128  channels → 0.31M params → forced to generalise

    This is the PRIMARY overfitting fix. A model that cannot store individual
    training images in its weights must learn transferable accident features.

    Head: 128-d GAP → Dropout(0.4) → Linear(64) → ReLU → Dropout(0.2) → Linear(1)
    (was 256-d GAP → Dropout(0.5) → Linear(128) → ReLU → Dropout(0.3) → Linear(1))
    """
    def __init__(self, dropout_high: float = 0.4, dropout_low: float = 0.2):
        super().__init__()
        self.block1 = ConvBlock(3,   16)   # 224 → 112
        self.block2 = ConvBlock(16,  32)   # 112 →  56
        self.block3 = ConvBlock(32,  64)   #  56 →  28
        self.block4 = ConvBlock(64,  128)  #  28 →  14

        self.gap = nn.AdaptiveAvgPool2d(1) # → 128-d vector

        self.head = nn.Sequential(
            nn.Dropout(dropout_high),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_low),
            nn.Linear(64, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        return self.head(x).squeeze(1)

    def freeze_early_blocks(self):
        for block in [self.block1, self.block2, self.block3]:
            for p in block.parameters():
                p.requires_grad = False
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen    = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        print(f"  [Freeze] Blocks 1-3: {frozen:,} params frozen")
        print(f"  [Freeze] Block 4+head: {trainable:,} params trainable")

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True
        print(f"  [Unfreeze] All {sum(p.numel() for p in self.parameters()):,} params trainable")


# ─── Loss ─────────────────────────────────────────────────────────────────────

class LabelSmoothingBCE(nn.Module):
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(logits, targets)


# ─── Early Stopping ───────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int, save_path: Path):
        self.patience   = patience
        self.save_path  = save_path
        self.best_loss  = float("inf")
        self.counter    = 0
        self.best_epoch = 0

    def __call__(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss:
            self.best_loss  = val_loss
            self.counter    = 0
            self.best_epoch = epoch
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), self.save_path)
            print(f"  ✓ Best saved  val_loss={val_loss:.4f}  epoch={epoch}")
            return False
        self.counter += 1
        print(f"  · No improvement {self.counter}/{self.patience}")
        return self.counter >= self.patience


# ─── Loss Curve ───────────────────────────────────────────────────────────────

def _save_loss_curve(history: list[dict], save_path: Path, phase: str = "") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed — skipping loss curve"); return

    epochs     = [r["epoch"]      for r in history]
    train_loss = [r["train_loss"] for r in history]
    val_loss   = [r["val_loss"]   for r in history]
    train_acc  = [r["train_acc"]  for r in history]
    val_acc    = [r["val_acc"]    for r in history]
    gap        = [r["loss_gap"]   for r in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"CNN Scratch v3 — {phase} Training Curves", fontsize=13)

    axes[0].plot(epochs, train_loss, label="train loss", color="steelblue", lw=2)
    axes[0].plot(epochs, val_loss,   label="val loss",   color="orangered", lw=2)
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_acc, label="train acc", color="steelblue", lw=2)
    axes[1].plot(epochs, val_acc,   label="val acc",   color="orangered", lw=2)
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)

    colors = ["green" if g <= 0.05 else "orange" if g <= 0.15 else "red" for g in gap]
    axes[2].bar(epochs, gap, color=colors, alpha=0.7)
    axes[2].axhline(0.05, color="orange", lw=1, linestyle="--", label="mild (0.05)")
    axes[2].axhline(0.15, color="red",    lw=1, linestyle="--", label="overfit (0.15)")
    axes[2].set_title("Val−Train Loss Gap\n(green=ok, orange=mild, red=overfit)")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Gap")
    axes[2].legend(fontsize=7); axes[2].grid(alpha=0.3)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"  [Saved] Loss curve → {save_path}")


# ─── Training Loop ────────────────────────────────────────────────────────────

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    use_mixup: bool = False,
    use_cutmix: bool = False,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            labels = labels.to(device)

            # v3: MixUp and CutMix are MUTUALLY EXCLUSIVE per batch
            # v2 applied both sequentially → compounded noise → val instability
            if is_train:
                r = random.random()
                if use_mixup and r < 0.40:
                    imgs, labels = mixup_batch(imgs, labels, MIXUP_ALPHA)
                elif use_cutmix and r < 0.60:   # only if MixUp didn't fire
                    imgs, labels = cutmix_batch(imgs, labels, CUTMIX_ALPHA)

            logits = model(imgs)
            loss   = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)  # was 1.0
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds       = (torch.sigmoid(logits) > 0.5).float()
            correct    += (preds == labels.round()).sum().item()
            total      += imgs.size(0)

    return total_loss / total, correct / total


# ─── Phase 1 ──────────────────────────────────────────────────────────────────

def train_phase1(model: AccidentCNN, data: dict) -> Path:
    print(f"\n{'─'*62}")
    print(f"[Phase 1] Backbone frozen — head warm-up")
    print(f"          Epochs={PHASE1_EPOCHS}  LR={PHASE1_LR0}  Batch={PHASE1_BATCH}\n")

    model.freeze_early_blocks()

    train_ds = AccidentDataset(data["train"], transform=get_phase1_transforms())
    val_ds   = AccidentDataset(data["val"],   transform=get_val_transforms())
    sampler  = make_soft_sampler(train_ds)

    train_loader = DataLoader(train_ds, batch_size=PHASE1_BATCH, sampler=sampler,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=PHASE1_BATCH, shuffle=False,
                              num_workers=4, pin_memory=True)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=PHASE1_LR0, weight_decay=WEIGHT_DECAY,
    )
    # ReduceLROnPlateau: LR only halves when val loss stagnates for 4 epochs.
    # Far more stable than CosineAnnealing which decays blindly every epoch.
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=4, min_lr=1e-6, verbose=False)

    save_dir  = PROJECT_NAME / "phase1" / "weights"
    best_path = save_dir / "best.pt"
    stopper   = EarlyStopping(patience=999, save_path=best_path)

    csv_path = PROJECT_NAME / "phase1" / "results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    history  = []

    for epoch in range(1, PHASE1_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, None,      DEVICE)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        lr_now = optimizer.param_groups[0]["lr"]
        gap    = val_loss - train_loss

        row = dict(epoch=epoch,
                   train_loss=round(train_loss, 4), train_acc=round(train_acc, 4),
                   val_loss=round(val_loss, 4),     val_acc=round(val_acc, 4),
                   loss_gap=round(gap, 4),           lr=f"{lr_now:.2e}")
        history.append(row)

        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            w.writeheader(); w.writerows(history)

        print(f"  Epoch {epoch:02d}/{PHASE1_EPOCHS} | "
              f"train {train_loss:.4f}/{train_acc:.3f} | "
              f"val {val_loss:.4f}/{val_acc:.3f} | "
              f"gap={gap:+.4f} | lr={lr_now:.2e} | {elapsed:.1f}s")

        stopper(val_loss, model, epoch)

    torch.save(model.state_dict(), save_dir / "last.pt")
    _save_loss_curve(history, PROJECT_NAME / "phase1" / "loss_curve.png", "Phase 1")
    print(f"\n[Phase 1 Done] Weights: {best_path}  |  CSV: {csv_path}\n")
    return best_path


# ─── Phase 2 ──────────────────────────────────────────────────────────────────

def train_phase2(phase1_best: Path, data: dict) -> Path:
    print(f"{'─'*62}")
    print(f"[Phase 2] Full fine-tune — all layers unfrozen")
    print(f"          Epochs={PHASE2_EPOCHS}  LR={PHASE2_LR0}  Batch={PHASE2_BATCH}")
    print(f"          Scheduler: ReduceLROnPlateau (halves LR on 4-epoch plateau)")
    print(f"          MixUp/CutMix: mutually exclusive  |  Sampler: soft 2:1\n")

    model = AccidentCNN(dropout_high=DROPOUT_HIGH, dropout_low=DROPOUT_LOW).to(DEVICE)
    model.load_state_dict(torch.load(phase1_best, map_location=DEVICE))
    model.unfreeze_all()

    train_ds = AccidentDataset(data["train"], transform=get_phase2_transforms())
    val_ds   = AccidentDataset(data["val"],   transform=get_val_transforms())
    sampler  = make_soft_sampler(train_ds)

    train_loader = DataLoader(train_ds, batch_size=PHASE2_BATCH, sampler=sampler,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=PHASE2_BATCH, shuffle=False,
                              num_workers=4, pin_memory=True)

    criterion = LabelSmoothingBCE(smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=PHASE2_LR0, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=4, min_lr=1e-7, verbose=False)

    save_dir  = PROJECT_NAME / "phase2" / "weights"
    best_path = save_dir / "best.pt"
    stopper   = EarlyStopping(patience=PATIENCE, save_path=best_path)

    csv_path = PROJECT_NAME / "phase2" / "results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    history  = []

    print("  Epoch  | Train loss/acc    | Val loss/acc      | Gap     | LR")
    print("  " + "─" * 68)

    for epoch in range(1, PHASE2_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, DEVICE,
            use_mixup=True, use_cutmix=True,
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, DEVICE)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        lr_now = optimizer.param_groups[0]["lr"]
        gap    = val_loss - train_loss

        row = dict(epoch=epoch,
                   train_loss=round(train_loss, 4), train_acc=round(train_acc, 4),
                   val_loss=round(val_loss, 4),     val_acc=round(val_acc, 4),
                   loss_gap=round(gap, 4),           lr=f"{lr_now:.2e}")
        history.append(row)

        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            w.writeheader(); w.writerows(history)

        print(f"  Epoch {epoch:02d}/{PHASE2_EPOCHS} | "
              f"train {train_loss:.4f}/{train_acc:.3f} | "
              f"val {val_loss:.4f}/{val_acc:.3f} | "
              f"gap={gap:+.4f} | lr={lr_now:.2e} | {elapsed:.1f}s")

        if stopper(val_loss, model, epoch):
            print(f"\n  [EarlyStopping] Fired at epoch {epoch}. "
                  f"Best was epoch {stopper.best_epoch} "
                  f"(val_loss={stopper.best_loss:.4f}).")
            break

    torch.save(model.state_dict(), save_dir / "last.pt")
    _save_loss_curve(history, PROJECT_NAME / "phase2" / "loss_curve.png", "Phase 2")

    print(f"\n[Phase 2 Done] Best weights : {best_path}")
    print(f"[Phase 2 Done] CSV           : {csv_path}")
    print("[CNN Scratch v3] Training complete.\n")
    print("── Expected improvements vs v2 ────────────────────────────────")
    print("  val loss:   stable convergence (no epoch-12 spike)")
    print("  gap bars:   mostly green/orange, no red")
    print("  precision:  0.657 → ~0.72-0.78 (fewer false positives)")
    print("  recall:     may drop slightly 0.977 → ~0.92-0.95 (acceptable)")
    print("  F1:         0.785 → ~0.82-0.86")
    print(f"\n  Test with:")
    print(f"  uv run python test_cnn_scratch.py --weights {best_path}\n")
    return best_path


# ─── Prerequisites ────────────────────────────────────────────────────────────

def check_prerequisites():
    print(f"\n{'='*62}")
    print("Custom CNN v3 — Accident Detection (overfitting fix)")
    print(f"{'='*62}")
    print("[Architecture]  AccidentCNN v3  |  16-32-64-128 ch  |  ~0.31M params")
    print("[vs v2]         32-64-128-256 ch  |  ~1.21M params  (4x reduction)")
    print()

    if torch.cuda.is_available():
        gpu  = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU]  {gpu}  |  VRAM: {vram:.1f} GB")
    else:
        print("[WARN] CUDA not available — training on CPU")

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(f"Dataset not found at '{DATA_YAML}'.")

    print(f"[DATA] Found: {DATA_YAML}")
    print(f"\n[All v3 fixes]")
    print(f"  PRIMARY  params        : 1.21M → 0.31M  (capacity matched to dataset)")
    print(f"  FIX 2    scheduler     : CosineAnnealing → ReduceLROnPlateau")
    print(f"  FIX 3    phase2 LR     : 1e-4  → 5e-5")
    print(f"  FIX 4    sampler       : full 1:1 → soft 2:1")
    print(f"  FIX 5    MixUp+CutMix  : both/batch → mutually exclusive")
    print(f"  FIX 6    grad clip     : 1.0   → 0.5")
    print(f"  FIX 7    patience      : 10    → 8\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    check_prerequisites()
    data = load_data_yaml(DATA_YAML)

    print("\n[Datasets]")
    model    = AccidentCNN(dropout_high=DROPOUT_HIGH, dropout_low=DROPOUT_LOW).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[Model] AccidentCNN v3  |  Parameters: {n_params/1e6:.3f}M")
    print(f"        v2 had 1.21M — this is {1.21/n_params*1e6:.1f}x smaller\n")

    phase1_best = train_phase1(model, data)
    train_phase2(phase1_best, data)


if __name__ == "__main__":
    main()