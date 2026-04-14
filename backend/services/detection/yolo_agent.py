import onnxruntime as ort
import numpy as np
import cv2
import uuid
import os
import glob
from typing import List, Tuple
from models.state import AccidentEvent, BoundingBox
import logging

logger = logging.getLogger("Simulation.YOLO")

# Your absolute paths
MODEL_PATH = "/home/aniruddh/projects/Multi-Agentic-Traffic_and_Emergency-Response-Coordinator/onnx_files_v2/best_yolov11n_v2.onnx"
DATASET_DIR = "/home/aniruddh/projects/Multi-Agentic-Traffic_and_Emergency-Response-Coordinator/dataset/Accident detection model.v2i.yolov8/train"


class DetectionAgent:
    def __init__(self):
        self.session = ort.InferenceSession(
            MODEL_PATH, providers=["CPUExecutionProvider"]
        )
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name

        expected_shape = input_meta.shape
        self.input_h = expected_shape[2] if isinstance(expected_shape[2], int) else 640
        self.input_w = expected_shape[3] if isinstance(expected_shape[3], int) else 640

    def _cherry_pick_accident_image(self) -> Tuple[str, np.ndarray]:
        """Scans the labels directory to find a guaranteed accident, then loads the image."""
        labels_path = os.path.join(DATASET_DIR, "labels")
        images_path = os.path.join(DATASET_DIR, "images")

        for label_file in glob.glob(os.path.join(labels_path, "*.txt")):
            with open(label_file, "r") as f:
                content = f.read().strip()
                if content:  # If the file isn't empty, it contains a bounding box label
                    image_filename = os.path.basename(label_file).replace(
                        ".txt", ".jpg"
                    )
                    image_filepath = os.path.join(images_path, image_filename)

                    if os.path.exists(image_filepath):
                        img = cv2.imread(image_filepath)
                        if img is not None:
                            logger.info(
                                f"Cherry-picked real dataset image: {image_filename}"
                            )
                            return image_filename, img
        return None, None

    def process_frames(self, location: tuple) -> AccidentEvent:
        filename, frame = self._cherry_pick_accident_image()

        if frame is None:
            logger.error("Could not find a valid accident image in the dataset.")
            return None

        # 1. Real Preprocessing
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (self.input_w, self.input_h))
        tensor = img_resized.transpose(2, 0, 1)  # HWC to CHW
        tensor = np.expand_dims(tensor, axis=0).astype(np.float32) / 255.0

        # 2. Real Inference
        outputs = self.session.run(None, {self.input_name: tensor})

        # 3. Real Postprocessing (YOLOv8/11 standard output shape: [1, classes+4, boxes])
        # We slice out the confidence scores (assuming class 0 is accident)
        output_array = outputs[0][0]
        scores = output_array[
            4:, :
        ]  # Confidence scores for all classes across all boxes
        max_conf = float(np.max(scores))  # Extract the absolute highest confidence

        logger.info(f"Inference complete. Max Confidence: {max_conf:.4f}")

        if max_conf > 0.4:  # Threshold
            return AccidentEvent(
                event_id=str(uuid.uuid4()),
                location=location,
                frames=[filename],
                detections=[],  # Omitting exact box coordinates for UI simplicity, keeping conf
                confidence=max_conf,
            )
        return None
