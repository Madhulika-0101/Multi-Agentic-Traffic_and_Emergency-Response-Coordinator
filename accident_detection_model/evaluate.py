from ultralytics import YOLO

def main():
    # Path to your NEW best weights from v2 training
    model = YOLO("runs/detect/accident_model_v2/weights/best.pt")

    # Run validation
    metrics = model.val(
        split='val',        # Ensure we are using the validation set
        conf=0.25,          # Standard confidence threshold
        iou=0.6,            # NMS IoU threshold
        imgsz=800,          # Match the training resolution
        workers=2           # Safe for Windows
    )

    print("\n--- Optimized Model Performance ---")
    print(f"mAP50:      {metrics.box.map50:.4f} (Main Project Goal)")
    print(f"mAP50-95:   {metrics.box.map:.4f}  (Box Precision)")
    print(f"Precision:  {metrics.box.mp:.4f}   (Accuracy of Alarms)")
    print(f"Recall:     {metrics.box.mr:.4f}   (Percentage of Accidents Caught)")
    print("------------------------------------\n")

if __name__ == '__main__':
    main()
