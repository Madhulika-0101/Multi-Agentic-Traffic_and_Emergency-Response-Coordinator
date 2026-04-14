from fastapi import WebSocket
from typing import List, Dict, Any
import logging
import json

logger = logging.getLogger("Simulation.Sockets")


class ConnectionManager:
    def __init__(self):
        # Store active websocket connections
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"Client connected. Total clients: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info(
                f"Client disconnected. Total clients: {len(self.active_connections)}"
            )

    async def send_personal_message(
        self, message: Dict[str, Any], websocket: WebSocket
    ):
        """Send a message to a specific client."""
        await websocket.send_text(json.dumps(message))

    async def broadcast(self, message: Dict[str, Any]):
        """Broadcast a message to all connected React clients."""
        payload = json.dumps(message)
        dead_connections = []

        for connection in self.active_connections:
            try:
                await connection.send_text(payload)
            except Exception as e:
                logger.error(f"Failed to send message to a client: {e}")
                dead_connections.append(connection)

        # Clean up dropped connections
        for dead in dead_connections:
            self.disconnect(dead)


# Global singleton instance to be imported by the API router and Coordinator
manager = ConnectionManager()
