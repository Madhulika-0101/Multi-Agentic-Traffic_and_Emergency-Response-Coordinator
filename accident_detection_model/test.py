from ultralytics import YOLO
import torch

def main():
    # 1. Load your best optimized weights
    # Ensure this path matches your latest successful training run
    model = YOLO("runs/detect/accident_model_v2/weights/best.pt")

    print("Running evaluation on the TEST set...")

    # 2. Run validation on the 'test' split
    # We keep imgsz=800 to match your high-resolution training
    metrics = model.val(
        data=r"C:\Users\madhu\Downloads\DL_Sem_4_Project\Accident detection model.v2i.yolov8\data.yaml",
        split='test',       # CRITICAL: This tells YOLO to use the test folder
        batch=4,            # Keep low for your 4GB VRAM
        imgsz=800,          # Must match training resolution
        conf=0.25,          # Confidence threshold
        iou=0.6,            # Intersection over Union threshold
        device=0,           # Use RTX 3050
        workers=2           # Safe for Windows
    )

    # 3. Print Final Test Metrics
    print("\n" + "="*40)
    print("FINAL TEST SET PERFORMANCE")
    print("="*40)
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print("="*40)
    
    # Optional: print fitness (weighted sum of metrics)
    print(f"Fitness Score: {metrics.fitness:.4f}")

if __name__ == '__main__':
    main()
