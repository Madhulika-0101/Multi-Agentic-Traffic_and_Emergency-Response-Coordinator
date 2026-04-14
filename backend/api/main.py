from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

from sockets.connection_manager import manager
from services.coordinator.coordinator import coordinator
from services.detection.yolo_agent import DetectionAgent

app = FastAPI()

# Allow React to talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

detection_agent = DetectionAgent()


class DetectRequest(BaseModel):
    location: List[float]


class AssignRequest(BaseModel):
    ambulance_id: str
    accident_id: str


class ArrivalRequest(BaseModel):
    ambulance_id: str
    accident_id: str


@app.post("/arrival")
async def trigger_arrival(req: ArrivalRequest):
    success = await coordinator.process_arrival(req.ambulance_id, req.accident_id)
    return {"status": "success" if success else "failed"}


@app.post("/detect")
async def trigger_detection(req: DetectRequest):
    # No frames passed from UI. Backend cherry-picks from disk.
    event = detection_agent.process_frames(location=tuple(req.location))
    if event:
        await coordinator.register_accident(event)
        return {"status": "detected", "event": event.model_dump()}
    return {"status": "no_accident"}


@app.post("/assign")
async def trigger_assignment(req: AssignRequest):
    success = await coordinator.assign_ambulance(req.ambulance_id, req.accident_id)
    return {"status": "success" if success else "failed"}


@app.websocket("/ws/simulation")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection open, await incoming messages if UI needs to send raw socket data
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
