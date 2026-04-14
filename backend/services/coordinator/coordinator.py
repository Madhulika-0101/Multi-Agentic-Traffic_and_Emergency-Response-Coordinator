import logging
from typing import Dict, List
from models.state import AccidentEvent, Ambulance
from sockets.connection_manager import manager
from services.routing.astar import RoutingEngine
from services.traffic.max_pressure import TrafficOptimizationAgent

logger = logging.getLogger("Simulation.Coordinator")


class CoordinatorAgent:
    async def process_arrival(self, ambulance_id: str, accident_id: str) -> bool:
        """Triggered by the UI when the ambulance physically reaches the accident."""
        amb = self.ambulances.get(ambulance_id)

        if not amb:
            return False

        # Update Backend Truth
        amb.status = "AVAILABLE"
        if amb.current_path:
            amb.position = amb.current_path[-1]  # Set position to destination node
        amb.current_path = []
        amb.assigned_accident_id = None

        # Remove the accident from backend memory
        if accident_id in self.accidents:
            del self.accidents[accident_id]

        logger.info(
            f"[{ambulance_id}] Arrived and freed. Accident {accident_id} cleared."
        )
        return True

    def __init__(self):
        # Global State tracking
        self.accidents: Dict[str, AccidentEvent] = {}
        self.ambulances: Dict[str, Ambulance] = {}

        # Sub-agents (Injected or instantiated here)
        self.traffic_agent = TrafficOptimizationAgent()

        # In a real system, graph generation happens here.
        # Mocking a basic Cartesian graph setup for the A* Engine.
        self._init_simulation_graph()

    def _init_simulation_graph(self):
        """Initializes the Cartesian grid for A* routing."""
        # 11x11 grid matches the 0-10 visible grid on the frontend canvas
        GRID_SIZE = 11
        nodes = {
            f"node_{x}_{y}": (x * 100.0, y * 100.0)
            for x in range(GRID_SIZE)
            for y in range(GRID_SIZE)
        }

        # Build bidirectional edges (roads) for the grid
        edges = {}
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                node = f"node_{x}_{y}"
                edges[node] = []

                # Connect to neighbors: (neighbor_id, distance_weight, direction)
                if y > 0:
                    edges[node].append((f"node_{x}_{y - 1}", 100.0, "N"))
                if y < GRID_SIZE - 1:
                    edges[node].append((f"node_{x}_{y + 1}", 100.0, "S"))
                if x > 0:
                    edges[node].append((f"node_{x - 1}_{y}", 100.0, "W"))
                if x < GRID_SIZE - 1:
                    edges[node].append((f"node_{x + 1}_{y}", 100.0, "E"))

        self.routing_engine = RoutingEngine(graph_nodes=nodes, graph_edges=edges)

        # Seed initial ambulances
        self.ambulances["AMB-001"] = Ambulance(
            id="AMB-001", position="node_1_1", status="AVAILABLE"
        )
        self.ambulances["AMB-002"] = Ambulance(
            id="AMB-002", position="node_8_8", status="AVAILABLE"
        )

    async def register_accident(self, event: AccidentEvent):
        """Triggered by the Detection Service when YOLO finds an accident."""
        self.accidents[event.event_id] = event
        logger.info(f"Registered new accident: {event.event_id} at {event.location}")

        # Broadcast to UI
        await manager.broadcast({"type": "NEW_ACCIDENT", "data": event.model_dump()})

    async def assign_ambulance(self, ambulance_id: str, accident_id: str) -> bool:
        """Triggered manually by the UI to assign an available ambulance."""
        amb = self.ambulances.get(ambulance_id)
        acc = self.accidents.get(accident_id)

        if not amb or not acc:
            logger.error("Invalid assignment: Ambulance or Accident not found.")
            return False

        if amb.status != "AVAILABLE":
            logger.warning(f"Ambulance {ambulance_id} is already {amb.status}.")
            return False

        # 1. Update State
        amb.status = "ASSIGNED"
        amb.assigned_accident_id = accident_id

        # Mapping Cartesian coordinate to nearest node ID (Simplified logic)
        target_node = (
            f"node_{int(acc.location[0] // 100)}_{int(acc.location[1] // 100)}"
        )

        # 2. Compute A* Path (Passes traffic agent for dynamic signal weights)
        logger.info(f"Computing route for {ambulance_id} to {target_node}")
        path = self.routing_engine.compute_path(
            start_node=amb.position,
            end_node=target_node,
            traffic_agent=self.traffic_agent,
        )
        amb.current_path = path

        # 3. Apply Max Pressure Overrides (Pre-empt traffic signals along path)
        for node in path:
            self.traffic_agent.optimize_intersection(
                node_id=node, ambulance_path=set(path)
            )

        # 4. Broadcast updated state to React UI
        await manager.broadcast(
            {
                "type": "AMBULANCE_ASSIGNED",
                "data": {
                    "ambulance_id": amb.id,
                    "accident_id": acc.event_id,
                    "path": path,
                    "status": amb.status,
                },
            }
        )

        return True


# Global singleton to share state across FastAPI endpoints
coordinator = CoordinatorAgent()
