from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
import shutil

from sockets.connection_manager import manager
from services.coordinator.coordinator import coordinator
from services.detection.yolo_agent import DetectionAgent

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount a static directory to serve the processed videos to React
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

detection_agent = DetectionAgent()


class AssignRequest(BaseModel):
    ambulance_id: str
    accident_id: str


class ArrivalRequest(BaseModel):
    ambulance_id: str
    accident_id: str


@app.post("/detect")
async def trigger_detection(
    location_x: float = Form(...),
    location_y: float = Form(...),
    video: UploadFile = File(...),
):
    # 1. Save uploaded video temporarily
    temp_input_path = f"static/temp_input_{video.filename}"
    with open(temp_input_path, "wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

    # 2. Process video using your PyTorch logic
    event = detection_agent.process_video(
        input_path=temp_input_path, location=(location_x, location_y)
    )

    # 3. Cleanup temp file
    if os.path.exists(temp_input_path):
        os.remove(temp_input_path)

    if event:
        await coordinator.register_accident(event)
        return {"status": "detected", "event": event.model_dump()}

    return {"status": "no_accident"}


@app.post("/assign")
async def trigger_assignment(req: AssignRequest):
    success = await coordinator.assign_ambulance(req.ambulance_id, req.accident_id)
    return {"status": "success" if success else "failed"}


@app.post("/arrival")
async def trigger_arrival(req: ArrivalRequest):
    success = await coordinator.process_arrival(req.ambulance_id, req.accident_id)
    return {"status": "success" if success else "failed"}


@app.websocket("/ws/simulation")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
