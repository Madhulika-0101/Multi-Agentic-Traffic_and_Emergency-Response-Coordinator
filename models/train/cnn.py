"""
Custom CNN — Accident Detection from Scratch  (v4 — RTX 4070 Optimized)
=====================================================================
Hardware: NVIDIA RTX 4070 Laptop (8GB VRAM) | 24GB System RAM
Added: Native ONNX export, robust P/R/F1 logging during epochs, and
advanced automated plotting.
"""

import csv
import time
import random
import gc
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

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_YAML = "dataset/data.yaml"
TRAIN_DIR = "dataset/train/images"
VAL_DIR = "dataset/valid/images"
TEST_DIR = "dataset/test/images"
PROJECT_NAME = Path("runs/cnn_scratch_rtx4070")
IMGSZ = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PHASE1_EPOCHS = 15
PHASE1_LR0 = 5e-4
PHASE1_BATCH = 64

PHASE2_EPOCHS = 40
PHASE2_LR0 = 5e-5
PHASE2_BATCH = 64

WEIGHT_DECAY = 3e-3
DROPOUT_HIGH = 0.4
DROPOUT_LOW = 0.2
LABEL_SMOOTHING = 0.1
PATIENCE = 8

MIXUP_ALPHA = 0.15
CUTMIX_ALPHA = 1.0
ERASING_PROB = 0.3

SAMPLER_ACCIDENT_WEIGHT = 2.0
SAMPLER_NO_ACCIDENT_WEIGHT = 1.0


# ─── Data Helpers ─────────────────────────────────────────────────────────────
def load_data_yaml(yaml_path: str) -> dict:
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    return {"train": Path(TRAIN_DIR), "val": Path(VAL_DIR), "test": Path(TEST_DIR)}


def image_has_accident(img_path: Path) -> int:
    label_path = img_path.parent.parent / "labels" / img_path.with_suffix(".txt").name
    return 1 if label_path.exists() and label_path.stat().st_size > 0 else 0


class AccidentDataset(Dataset):
    def __init__(self, img_dir: Path, transform=None):
        self.transform = transform
        self.samples = [
            (p, image_has_accident(p))
            for p in sorted(Path(img_dir).iterdir())
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        return (
            self.transform(Image.open(path).convert("RGB"))
            if self.transform
            else Image.open(path).convert("RGB")
        ), torch.tensor(label, dtype=torch.float32)

    def get_labels(self):
        return [l for _, l in self.samples]


def make_soft_sampler(dataset: AccidentDataset):
    labels = dataset.get_labels()
    weights = [
        SAMPLER_ACCIDENT_WEIGHT if l == 1 else SAMPLER_NO_ACCIDENT_WEIGHT
        for l in labels
    ]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def get_phase1_transforms():
    return transforms.Compose(
        [
            transforms.Resize((IMGSZ, IMGSZ)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.4, 0.5, 0.015),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def get_phase2_transforms():
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(IMGSZ, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(5),
            transforms.ColorJitter(0.5, 0.6, 0.015),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=ERASING_PROB, scale=(0.02, 0.2)),
        ]
    )


def get_val_transforms():
    return transforms.Compose(
        [
            transforms.Resize((IMGSZ, IMGSZ)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def mixup_batch(imgs, labels, alpha):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    return lam * imgs + (1 - lam) * imgs[idx], lam * labels + (1 - lam) * labels[idx]


def cutmix_batch(imgs, labels, alpha):
    lam, idx, (_, _, H, W) = (
        np.random.beta(alpha, alpha),
        torch.randperm(imgs.size(0), device=imgs.device),
        imgs.shape,
    )
    cut_h, cut_w = int(H * np.sqrt(1 - lam)), int(W * np.sqrt(1 - lam))
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1, x2, y1, y2 = (
        max(0, cx - cut_w // 2),
        min(W, cx + cut_w // 2),
        max(0, cy - cut_h // 2),
        min(H, cy + cut_h // 2),
    )
    mixed = imgs.clone()
    mixed[:, :, y1:y2, x1:x2] = imgs[idx, :, y1:y2, x1:x2]
    return mixed, (1 - ((x2 - x1) * (y2 - y1) / (H * W))) * labels + (
        (x2 - x1) * (y2 - y1) / (H * W)
    ) * labels[idx]


def get_optimizer_groups(model: nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() < 2:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


# ─── Model Components ─────────────────────────────────────────────────────────
class RMSNorm2d(nn.Module):
    def __init__(self, num_features: int, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_features))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x**2, dim=1, keepdim=True) + self.eps)
        return (x / rms) * self.weight.view(1, -1, 1, 1)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            RMSNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            RMSNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.layer_scale = nn.Parameter(torch.ones(out_ch) * 1e-4)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.block(x)
        out = out * self.layer_scale.view(1, -1, 1, 1) + identity
        out = self.relu(out)
        return self.pool(out)


class AccidentCNN(nn.Module):
    def __init__(self, dropout_high=0.4, dropout_low=0.2):
        super().__init__()
        self.block1 = ConvBlock(3, 16)
        self.block2 = ConvBlock(16, 32)
        self.block3 = ConvBlock(32, 64)
        self.block4 = ConvBlock(64, 128)
        self.gap = nn.AdaptiveAvgPool2d(1)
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
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.block4(self.block3(self.block2(self.block1(x))))
        return self.head(self.gap(x).view(x.size(0), -1)).squeeze(1)

    def freeze_early_blocks(self):
        for block in [self.block1, self.block2, self.block3]:
            for p in block.parameters():
                p.requires_grad = False

    def unfreeze_block(self, block_idx: int):
        blocks = {1: self.block1, 2: self.block2, 3: self.block3}
        for p in blocks[block_idx].parameters():
            p.requires_grad = True


# ─── Loss & Plotting ──────────────────────────────────────────────────────────
class LabelSmoothingBCE(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing, self.bce = smoothing, nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        return self.bce(logits, targets * (1 - self.smoothing) + 0.5 * self.smoothing)


class EarlyStopping:
    def __init__(self, patience, save_path):
        self.patience, self.save_path, self.best_loss, self.counter, self.best_epoch = (
            patience,
            save_path,
            float("inf"),
            0,
            0,
        )

    def __call__(self, val_loss, model, epoch):
        if val_loss < self.best_loss:
            self.best_loss, self.counter, self.best_epoch = val_loss, 0, epoch
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), self.save_path)
            return False
        self.counter += 1
        return self.counter >= self.patience


def generate_plots(history: list[dict], save_dir: Path, title: str) -> None:
    if not HAS_MPL:
        return
    epochs = [r["epoch"] for r in history]
    t_loss, v_loss = (
        [r["train_loss"] for r in history],
        [r["val_loss"] for r in history],
    )
    v_acc = [r["val_acc"] for r in history]
    gap = [r["loss_gap"] for r in history]

    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standard Curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"{title} — Standard Metrics", fontsize=13)
    axes[0].plot(epochs, t_loss, label="Train Loss", color="steelblue", lw=2)
    axes[0].plot(epochs, v_loss, label="Val Loss", color="orangered", lw=2)
    axes[0].set_title("BCE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, v_acc, label="Val Accuracy", color="forestgreen", lw=2)
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    colors = ["green" if g <= 0.05 else "orange" if g <= 0.15 else "red" for g in gap]
    axes[2].bar(epochs, gap, color=colors, alpha=0.7)
    axes[2].axhline(0.05, color="orange", lw=1, linestyle="--")
    axes[2].axhline(0.15, color="red", lw=1, linestyle="--")
    axes[2].set_title("Val−Train Loss Gap")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "standard_curves.png", dpi=120)
    plt.close(fig)

    # 2. Convergence Velocity
    try:
        velocity = np.gradient(t_loss)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(epochs, velocity, color="crimson", lw=2, label="Velocity (Derivative)")
        ax.axhline(0, color="black", linestyle="--", alpha=0.5)
        ax.fill_between(
            epochs,
            0,
            velocity,
            where=(velocity < 0),
            color="green",
            alpha=0.3,
            label="Improving",
        )
        ax.fill_between(
            epochs,
            0,
            velocity,
            where=(velocity > 0),
            color="red",
            alpha=0.3,
            label="Degrading",
        )
        ax.set_title(f"{title} — Loss Convergence Velocity")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Rate of Change")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(save_dir / "convergence_velocity.png", dpi=120)
        plt.close(fig)
    except Exception as e:
        print(f"[WARN] Velocity plot failed: {e}")

    # 3. Radar Performance Chart
    try:
        acc = history[-1]["val_acc"]
        p = history[-1]["val_precision"]
        r = history[-1]["val_recall"]
        f1 = history[-1]["val_f1"]
        labels = np.array(["Accuracy", "Precision", "Recall", "F1-Score"])
        stats = np.array([acc, p, r, f1])
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
        stats = np.concatenate((stats, [stats[0]]))
        angles = np.concatenate((angles, [angles[0]]))

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        ax.fill(angles, stats, color="indigo", alpha=0.25)
        ax.plot(angles, stats, color="indigo", linewidth=2)
        ax.set_yticklabels([])
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels)
        ax.set_title(f"{title} — Final Performance Radar", y=1.1)
        fig.tight_layout()
        fig.savefig(save_dir / "performance_radar.png", dpi=120)
        plt.close(fig)
    except Exception as e:
        print(f"[WARN] Radar plot failed: {e}")


# ─── Training Loop ────────────────────────────────────────────────────────────
def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    use_mixup=False,
    use_cutmix=False,
):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    true_pos, false_pos, false_neg = 0, 0, 0

    with torch.set_grad_enabled(is_train):
        for imgs, labels in loader:
            imgs, labels = (
                imgs.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )
            if is_train:
                r = random.random()
                if use_mixup and r < 0.40:
                    imgs, labels = mixup_batch(imgs, labels, MIXUP_ALPHA)
                elif use_cutmix and r < 0.60:
                    imgs, labels = cutmix_batch(imgs, labels, CUTMIX_ALPHA)

            with torch.amp.autocast("cuda"):
                logits = model(imgs)
                loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * imgs.size(0)
            preds = (torch.sigmoid(logits) > 0.5).float()

            correct += (preds == labels.round()).sum().item()
            total += imgs.size(0)

            # Metric tracking for Radar chart
            true_pos += ((preds == 1) & (labels.round() == 1)).sum().item()
            false_pos += ((preds == 1) & (labels.round() == 0)).sum().item()
            false_neg += ((preds == 0) & (labels.round() == 1)).sum().item()

    acc = correct / max(total, 1)
    precision = true_pos / max(true_pos + false_pos, 1)
    recall = true_pos / max(true_pos + false_neg, 1)
    f1 = 2 * (precision * recall) / max(precision + recall, 1e-8)

    return total_loss / total, acc, precision, recall, f1


# ─── Phase execution ──────────────────────────────────────────────────────────
def train_phase1(model, data):
    print(f"\n[Phase 1] Backbone frozen — head warm-up | AMP Enabled")
    model.freeze_early_blocks()

    train_ds = AccidentDataset(data["train"], transform=get_phase1_transforms())
    val_ds = AccidentDataset(data["val"], transform=get_val_transforms())
    train_loader = DataLoader(
        train_ds,
        batch_size=PHASE1_BATCH,
        sampler=make_soft_sampler(train_ds),
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=PHASE1_BATCH, shuffle=False, num_workers=4, pin_memory=True
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(get_optimizer_groups(model, WEIGHT_DECAY), lr=PHASE1_LR0)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6
    )
    scaler = torch.cuda.amp.GradScaler()

    best_path = PROJECT_NAME / "phase1" / "weights" / "best.pt"
    stopper = EarlyStopping(patience=999, save_path=best_path)
    csv_path = PROJECT_NAME / "phase1" / "results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, PHASE1_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc, _, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, scaler, DEVICE
        )
        val_loss, val_acc, val_p, val_r, val_f1 = run_epoch(
            model, val_loader, criterion, None, None, DEVICE
        )
        scheduler.step(val_loss)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_precision": val_p,
            "val_recall": val_r,
            "val_f1": val_f1,
            "loss_gap": val_loss - train_loss,
        }
        history.append(row)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            w.writeheader()
            w.writerows(history)

        print(
            f"  Epoch {epoch:02d}/{PHASE1_EPOCHS} | T_loss: {train_loss:.4f} | V_loss: {val_loss:.4f} | {time.time() - t0:.1f}s"
        )
        stopper(val_loss, model, epoch)
        gc.collect()
        torch.cuda.empty_cache()

    generate_plots(history, PROJECT_NAME / "plots" / "phase1", "CNN Scratch (Phase 1)")
    return best_path


def train_phase2(phase1_best, data):
    print(f"\n[Phase 2] Progressive Staged Unfreezing | AMP Enabled")
    model = AccidentCNN(dropout_high=DROPOUT_HIGH, dropout_low=DROPOUT_LOW).to(DEVICE)
    model.load_state_dict(torch.load(phase1_best, map_location=DEVICE))
    model.freeze_early_blocks()

    train_ds = AccidentDataset(data["train"], transform=get_phase2_transforms())
    val_ds = AccidentDataset(data["val"], transform=get_val_transforms())
    train_loader = DataLoader(
        train_ds,
        batch_size=PHASE2_BATCH,
        sampler=make_soft_sampler(train_ds),
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=PHASE2_BATCH, shuffle=False, num_workers=4, pin_memory=True
    )

    criterion = LabelSmoothingBCE(smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(get_optimizer_groups(model, WEIGHT_DECAY), lr=PHASE2_LR0)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-7
    )
    scaler = torch.cuda.amp.GradScaler()

    best_path = PROJECT_NAME / "phase2" / "weights" / "best.pt"
    stopper = EarlyStopping(patience=PATIENCE, save_path=best_path)
    csv_path = PROJECT_NAME / "phase2" / "results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, PHASE2_EPOCHS + 1):
        if epoch == 1:
            model.unfreeze_block(3)
            optimizer.add_param_group(
                {
                    "params": filter(
                        lambda p: p.requires_grad, model.block3.parameters()
                    ),
                    "weight_decay": WEIGHT_DECAY,
                }
            )
        elif epoch == 5:
            model.unfreeze_block(2)
            optimizer.add_param_group(
                {
                    "params": filter(
                        lambda p: p.requires_grad, model.block2.parameters()
                    ),
                    "weight_decay": WEIGHT_DECAY,
                }
            )
        elif epoch == 10:
            model.unfreeze_block(1)
            optimizer.add_param_group(
                {
                    "params": filter(
                        lambda p: p.requires_grad, model.block1.parameters()
                    ),
                    "weight_decay": WEIGHT_DECAY,
                }
            )

        t0 = time.time()
        train_loss, train_acc, _, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            DEVICE,
            use_mixup=True,
            use_cutmix=True,
        )
        val_loss, val_acc, val_p, val_r, val_f1 = run_epoch(
            model, val_loader, criterion, None, None, DEVICE
        )
        scheduler.step(val_loss)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_precision": val_p,
            "val_recall": val_r,
            "val_f1": val_f1,
            "loss_gap": val_loss - train_loss,
        }
        history.append(row)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            w.writeheader()
            w.writerows(history)

        print(
            f"  Epoch {epoch:02d}/{PHASE2_EPOCHS} | T_loss: {train_loss:.4f} | V_loss: {val_loss:.4f} | Gap: {val_loss - train_loss:+.4f} | {time.time() - t0:.1f}s"
        )
        if stopper(val_loss, model, epoch):
            break
        gc.collect()
        torch.cuda.empty_cache()

    generate_plots(history, PROJECT_NAME / "plots" / "phase2", "CNN Scratch (Phase 2)")

    # EXPORT TO ONNX
    print(f"\n[Export] Converting best Custom CNN weights to ONNX format...")
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    model.eval()
    dummy_input = torch.randn(1, 3, IMGSZ, IMGSZ, device=DEVICE)
    onnx_path = PROJECT_NAME / "phase2" / "weights" / "best.onnx"
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print(f"[Export Complete] ONNX saved to: {onnx_path}")


def main():
    data = load_data_yaml(DATA_YAML)
    model = AccidentCNN(dropout_high=DROPOUT_HIGH, dropout_low=DROPOUT_LOW).to(DEVICE)
    phase1_best = train_phase1(model, data)
    train_phase2(phase1_best, data)


if __name__ == "__main__":
    main()
