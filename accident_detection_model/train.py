from ultralytics import YOLO
import torch

def main():
    # 1. Hardware Check & Memory Management
    print("CUDA Available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        # Clear any fragmented memory before starting
        torch.cuda.empty_cache()

    # 2. Load the model
    # We use the 'small' version to balance accuracy and laptop performance
    model = YOLO("yolov8s.pt")

    # 3. Start Training
    # Removed the invalid 'blur' argument
    results = model.train(
        data=r"C:\Users\madhu\Downloads\DL_Sem_4_Project\Accident detection model.v2i.yolov8\data.yaml",
        epochs=100,         # High limit, but 'patience' will stop it early if needed
        patience=20,        # Stops training if no improvement for 20 epochs
        imgsz=800,          # High resolution to help find small accident details
        batch=4,            # Reduced to 4 to prevent Out of Memory (OOM) on 4GB VRAM
        optimizer='AdamW',  # Better convergence for custom datasets
        lr0=0.001,
        lrf=0.01,
        mosaic=1.0,         # Combines 4 images into 1 to improve scene variety
        mixup=0.1,          # Blends two images to help with overlapping cars
        name="accident_model_v2",
        device=0,           # Forces use of the RTX 3050
        workers=4,          # Standard for Windows
        exist_ok=True       # Overwrites the folder if you restart the script
    )

    print("Training completed successfully!")

if __name__ == '__main__':
    main()
