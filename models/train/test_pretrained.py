import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import pandas as pd
from pathlib import Path
from PIL import Image
from ultralytics import YOLO, RTDETR
import matplotlib.pyplot as plt

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_YAML = "dataset/data.yaml"
# As requested: parent's parent's directory -> runs/detect/runs/
BASE_RUNS_DIR = Path("../../runs/detect/runs")

IMGSZ_YOLO = 640
IMGSZ_CNN = 224
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS_TO_EVAL = [
    {
        "name": "RT-DETR-L",
        "path": BASE_RUNS_DIR / "rtdetrl/phase2/weights/best.pt",
        "type": "RTDETR",
    },
    {
        "name": "YOLOv8s",
        "path": BASE_RUNS_DIR / "yolov8s/phase2/weights/best.pt",
        "type": "YOLO",
    },
    {
        "name": "YOLOv11-nano",
        "path": BASE_RUNS_DIR / "yolov11n/phase2/weights/best.pt",
        "type": "YOLO",
    },
    {
        "name": "Custom CNN",
        "path": "runs/cnn_scratch_rtx4070/phase2/weights/best.pt",
        "type": "CNN",
    },
]


# ─── CNN Architecture & Data Loading (Required for PyTorch Eval) ──────────────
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
    def __init__(self):
        super().__init__()
        self.block1 = ConvBlock(3, 16)
        self.block2 = ConvBlock(16, 32)
        self.block3 = ConvBlock(32, 64)
        self.block4 = ConvBlock(64, 128)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.block4(self.block3(self.block2(self.block1(x))))
        return self.head(self.gap(x).view(x.size(0), -1)).squeeze(1)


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
        img = Image.open(path).convert("RGB")
        return self.transform(img) if self.transform else img, torch.tensor(
            label, dtype=torch.float32
        )


def get_cnn_transforms():
    return transforms.Compose(
        [
            transforms.Resize((IMGSZ_CNN, IMGSZ_CNN)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


# ─── Evaluation Logic ─────────────────────────────────────────────────────────


def generate_result_image(model_name: str, results: list):
    """Generates an image with a text box/table of the metrics."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.axis("tight")
    ax.axis("off")

    ax.set_title(
        f"Performance Metrics: {model_name}", fontsize=16, fontweight="bold", pad=15
    )

    # Define columns (Accuracy removed)
    columns = [
        "Split",
        "mAP@0.5",
        "mAP@0.5:0.95",
        "Precision",
        "Recall",
        "F1 Score",
        "Speed (img/s)",
    ]
    table_data = []

    for row in results:
        table_data.append(
            [
                row.get("Split", "-"),
                row.get("mAP@0.5", "N/A"),
                row.get("mAP@0.5:0.95", "N/A"),
                row.get("Precision", "-"),
                row.get("Recall", "-"),
                row.get("F1 Score", "-"),
                row.get("Speed (img/sec)", "-"),
            ]
        )

    # Create matplotlib table
    table = ax.table(
        cellText=table_data, colLabels=columns, loc="center", cellLoc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.8)

    # Style header row
    for (i, j), cell in table.get_celld().items():
        if i == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor("#2c3e50")
        else:
            cell.set_facecolor("#ecf0f1" if i % 2 == 0 else "#ffffff")

    plt.tight_layout()
    save_path = f"{model_name.replace(' ', '_').lower()}_metrics_table.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Saved metrics image to {save_path}")


def evaluate_cnn(model_info):
    model_path = Path(model_info["path"])
    if not model_path.exists():
        print(f"[Warning] CNN weights not found at {model_path}")
        return []

    print(f"\n{'=' * 50}\nEvaluating {model_info['name']}\n{'=' * 50}")

    model = AccidentCNN().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    results = []
    transforms_val = get_cnn_transforms()

    for split in ["valid", "test"]:
        print(f"\nRunning on {split.upper()} split...")
        dataset = AccidentDataset(
            Path(f"dataset/{split}/images"), transform=transforms_val
        )
        loader = DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4
        )

        total = 0
        true_pos, false_pos, false_neg = 0, 0, 0

        start_time = time.time()
        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                logits = model(imgs)
                preds = (torch.sigmoid(logits) > 0.5).float()

                total += imgs.size(0)
                true_pos += ((preds == 1) & (labels == 1)).sum().item()
                false_pos += ((preds == 1) & (labels == 0)).sum().item()
                false_neg += ((preds == 0) & (labels == 1)).sum().item()
        total_time = time.time() - start_time

        p = true_pos / max(true_pos + false_pos, 1)
        r = true_pos / max(true_pos + false_neg, 1)
        f1 = 2 * (p * r) / max(p + r, 1e-8)
        img_sec = total / total_time if total_time > 0 else 0

        results.append(
            {
                "Model": model_info["name"],
                "Split": "Val" if split == "valid" else "Test",
                "mAP@0.5": "N/A",
                "mAP@0.5:0.95": "N/A",
                "Precision": round(p, 4),
                "Recall": round(r, 4),
                "F1 Score": round(f1, 4),
                "Speed (img/sec)": round(img_sec, 2),
            }
        )

    return results


def evaluate_yolo_rtdetr(model_info):
    model_path = Path(model_info["path"])
    if not model_path.exists():
        print(f"[Warning] Weights not found for {model_info['name']} at {model_path}")
        return []

    print(f"\n{'=' * 50}\nEvaluating {model_info['name']}\n{'=' * 50}")

    model = YOLO(model_path) if model_info["type"] == "YOLO" else RTDETR(model_path)
    results = []

    for split in ["val", "test"]:
        print(f"\nRunning on {split.upper()} split...")
        try:
            metrics = model.val(
                data=DATA_YAML,
                split=split,
                imgsz=IMGSZ_YOLO,
                batch=BATCH_SIZE,
                verbose=False,
            )

            p = metrics.results_dict.get("metrics/precision(B)", 0)
            r = metrics.results_dict.get("metrics/recall(B)", 0)
            map50 = metrics.results_dict.get("metrics/mAP50(B)", 0)
            map95 = metrics.results_dict.get("metrics/mAP50-95(B)", 0)
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

            speed_dict = metrics.speed
            total_time_ms = (
                speed_dict.get("preprocess", 0)
                + speed_dict.get("inference", 0)
                + speed_dict.get("postprocess", 0)
            )
            img_sec = 1000.0 / total_time_ms if total_time_ms > 0 else 0.0

            results.append(
                {
                    "Model": model_info["name"],
                    "Split": split.capitalize(),
                    "mAP@0.5": round(map50, 4),
                    "mAP@0.5:0.95": round(map95, 4),
                    "Precision": round(p, 4),
                    "Recall": round(r, 4),
                    "F1 Score": round(f1, 4),
                    "Speed (img/sec)": round(img_sec, 2),
                }
            )
        except Exception as e:
            print(
                f"[Error] Failed to evaluate {model_info['name']} on {split} split: {e}"
            )

    return results


def main():
    all_results = []

    for model_info in MODELS_TO_EVAL:
        if model_info["type"] == "CNN":
            res = evaluate_cnn(model_info)
        else:
            res = evaluate_yolo_rtdetr(model_info)

        if res:
            generate_result_image(model_info["name"], res)
            all_results.extend(res)

    if not all_results:
        print("\nNo evaluation results generated. Ensure model weights exist.")
        return

    # Print Textual DataFrame
    df = pd.DataFrame(all_results)
    print("\n\n" + "=" * 80)
    print("FINAL EVALUATION RESULTS")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)

    # Calculate Overall Winner
    test_df = df[df["Split"] == "Test"].copy()
    if not test_df.empty:
        # We replace N/A with 0 for sorting purposes
        test_df_sortable = test_df.replace("N/A", 0)
        best_model_row = test_df_sortable.sort_values(
            by=["F1 Score", "mAP@0.5:0.95"], ascending=[False, False]
        ).iloc[0]

        print("\n🏆 THE OVERALL BEST MODEL 🏆")
        print(f"Model Name:      {best_model_row['Model']}")
        print(f"Test F1 Score:   {best_model_row['F1 Score']}")
        if best_model_row["mAP@0.5:0.95"] != 0:
            print(f"Test mAP@0.5:95: {best_model_row['mAP@0.5:0.95']}")
        print(f"Speed:           {best_model_row['Speed (img/sec)']} img/sec")
        print("=" * 80)


if __name__ == "__main__":
    main()
