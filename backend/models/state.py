from pydantic import BaseModel
from typing import List, Tuple, Dict, Optional
import uuid


class BoundingBox(BaseModel):
    x: float
    y: float
    w: float
    h: float
    confidence: float
    label: str


class AccidentEvent(BaseModel):
    event_id: str
    location: Tuple[float, float]  # (x, y) on Cartesian map
    frames: List[str]  # File paths or base64
    detections: List[BoundingBox]
    confidence: float
    status: str = "ACTIVE"  # ACTIVE, RESOLVED


class Ambulance(BaseModel):
    id: str
    position: str  # Node ID
    status: str  # AVAILABLE, ASSIGNED
    assigned_accident_id: Optional[str] = None
    current_path: List[str] = []  # List of Node IDs
