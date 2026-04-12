from ultralytics import YOLO
import torch
import sys


def get_hardware_config():
    """Detects GPU and returns optimized training/validation parameters."""
    config = {
        "batch_train": 4,  # Default safe batch size
        "workers_train": 4,  # Default safe workers
        "batch_val": 4,
        "workers_val": 2,
        "device": "cpu",
        "gpu_name": "CPU",
    }

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        config["device"] = 0
        config["gpu_name"] = gpu_name

        if "3050" in gpu_name:
            print(
                f"\n[INFO] Detected {gpu_name}: Applying conservative 4GB VRAM limits."
            )
            config["batch_train"] = 4
            config["workers_train"] = 4
            config["batch_val"] = 4
            config["workers_val"] = 2

        elif "4070" in gpu_name:
            print(
                f"\n[INFO] Detected {gpu_name}: Maximizing batch size and workers for high speed."
            )
            config["batch_train"] = 16  # Scales up to utilize 8GB/12GB VRAM
            config["workers_train"] = 8  # Increases CPU threads for faster data loading
            config["batch_val"] = 16
            config["workers_val"] = 4

        else:
            print(f"\n[INFO] Detected {gpu_name}: Using balanced default GPU settings.")
            config["batch_train"] = 8
            config["workers_train"] = 4
            config["batch_val"] = 8
            config["workers_val"] = 4

        # Clear any fragmented memory before starting
        torch.cuda.empty_cache()

    return config


def train_model(config):
    print("\n--- Starting Training ---")
    model = YOLO("yolov8s.pt")

    results = model.train(
        data=r"dataset/Accident detection model.v2i.yolov8/data.yaml",
        epochs=100,
        patience=20,
        imgsz=800,
        batch=config["batch_train"],  # Dynamic based on GPU
        workers=config["workers_train"],  # Dynamic based on GPU
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        mosaic=1.0,
        mixup=0.1,
        name="accident_model_v2",
        device=config["device"],  # Dynamically assigned
        exist_ok=True,
    )
    print("Training completed successfully!\n")


def evaluate_model(config):
    print("\n--- Starting Evaluation (Validation Set) ---")
    model = YOLO("model/weights/best.pt")

    metrics = model.val(
        data=r"dataset/Accident detection model.v2i.yolov8/data.yaml",
        split="val",
        conf=0.25,
        iou=0.6,
        imgsz=800,
        batch=config["batch_val"],  # Dynamic based on GPU
        workers=config["workers_val"],  # Dynamic based on GPU
        device=config["device"],
    )

    print("\n--- Optimized Model Performance ---")
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print("------------------------------------\n")


def test_model(config):
    print("\n--- Starting Testing (Test Set) ---")
    model = YOLO("model/weights/best.pt")

    metrics = model.val(
        data=r"dataset/Accident detection model.v2i.yolov8/data.yaml",
        split="test",
        imgsz=800,
        conf=0.25,
        iou=0.6,
        batch=config["batch_val"],  # Dynamic based on GPU
        workers=config["workers_val"],  # Dynamic based on GPU
        device=config["device"],
    )

    print("\n" + "=" * 40)
    print("FINAL TEST SET PERFORMANCE")
    print("=" * 40)
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print("=" * 40)
    print(f"Fitness Score: {metrics.fitness:.4f}\n")


def main():
    # Detect GPU and set parameters once at startup
    config = get_hardware_config()

    while True:
        print("=========================================")
        print(f" YOLOv8 Pipeline - Active GPU: {config['gpu_name']} ")
        print("=========================================")
        print("1. Train Model")
        print("2. Evaluate Model (Validation Set)")
        print("3. Test Model (Test Set)")
        print("4. Exit")
        print("=========================================")

        choice = input("Enter your choice (1-4): ").strip()

        if choice == "1":
            train_model(config)
        elif choice == "2":
            evaluate_model(config)
        elif choice == "3":
            test_model(config)
        elif choice == "4":
            print("\nExiting the program...")
            sys.exit(0)
        else:
            print("\nInvalid input. Please enter a number between 1 and 4.\n")


if __name__ == "__main__":
    main()
