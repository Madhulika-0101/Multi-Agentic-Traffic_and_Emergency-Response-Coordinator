import cv2
import numpy as np
from ultralytics import YOLO
import uuid
import os
import logging
from models.state import AccidentEvent

logger = logging.getLogger("Simulation.YOLO")
MODEL_PATH = "/home/aniruddh/projects/Multi-Agentic-Traffic_and_Emergency-Response-Coordinator/model/weights/best.pt"


class DetectionAgent:
    def __init__(self):
        self.model = YOLO(MODEL_PATH)
        self.conf_threshold = 0.25
        self.color = (0, 0, 255)  # Red BGR
        self.alpha = 0.3

    def draw_translucent_box(self, img, box):
        x1, y1, x2, y2 = map(int, box)
        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), self.color, -1)
        cv2.addWeighted(overlay, self.alpha, img, 1 - self.alpha, 0, img)
        cv2.rectangle(img, (x1, y1), (x2, y2), self.color, 2)

    def process_video(self, input_path: str, location: tuple) -> AccidentEvent:
        cap = cv2.VideoCapture(input_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        event_id = str(uuid.uuid4())
        output_filename = f"output_{event_id}.webm"
        output_path = os.path.join("static", output_filename)

        # Use avc1 for HTML5 browser compatibility
        fourcc = cv2.VideoWriter_fourcc(*"vp80")
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        max_conf = 0.0
        accident_detected = False

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Run inference
            results = self.model.predict(frame, conf=self.conf_threshold, verbose=False)

            if results[0].boxes is not None and len(results[0].boxes) > 0:
                accident_detected = True
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()

                max_conf = max(max_conf, float(np.max(confs)))

                for box in boxes:
                    self.draw_translucent_box(frame, box)

            out.write(frame)

        cap.release()
        out.release()

        if accident_detected:
            # Return the event with the URL pointing to the processed video
            return AccidentEvent(
                event_id=event_id,
                location=location,
                frames=[f"http://localhost:8000/static/{output_filename}"],
                detections=[],
                confidence=max_conf,
            )
        return None
