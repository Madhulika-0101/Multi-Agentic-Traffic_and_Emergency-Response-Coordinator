#!/bin/bash
# ==============================================================================
# Serial Training Coordinator — Zero Human Intervention
# ==============================================================================
# This script runs all four models sequentially. 
# Because each model runs in its own isolated Python process, the OS will 
# naturally and completely wipe all VRAM and System RAM when the process exits.
# We include a 10-second sleep between runs to ensure the NVIDIA driver and OS 
# memory managers have fully reclaimed the hardware before the next run starts.

set -e # Exit immediately if any command fails

echo "======================================================="
echo " Starting Serial Training Pipeline"
echo "======================================================="

# 1. YOLOv11-nano
echo ">>> [1/4] Training YOLOv11-nano..."
uv run yolov11n.py
echo ">>> YOLOv11-nano complete. Reclaiming memory..."
sleep 10

# 2. YOLOv8s
echo ">>> [2/4] Training YOLOv8s..."
uv run yolov8s.py
echo ">>> YOLOv8s complete. Reclaiming memory..."
sleep 10

# 3. RT-DETR-L
echo ">>> [3/4] Training RT-DETR-L..."
uv run rtdetr-l.py
echo ">>> RT-DETR-L complete. Reclaiming memory..."
sleep 10

# 4. Custom CNN
echo ">>> [4/4] Training Custom CNN..."
uv run cnn.py
echo ">>> Custom CNN complete. Reclaiming memory..."
sleep 10

echo "======================================================="
echo " Pipeline Complete. All models trained and saved to .onnx!"
echo "======================================================="
