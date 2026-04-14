class Intersection:
    def __init__(self, node_id):
        self.node_id = node_id
        # Queues on incoming edges: dict mapping edge_id to queue length
        self.queues = {"N": 10, "S": 5, "E": 20, "W": 2}
        self.flow_rate = 2.0  # vehicles per second (heuristic)
        self.downstream_pressure = 5.0  # Average downstream congestion
        self.current_green_phase = "N-S"


class TrafficOptimizationAgent:
    def __init__(self):
        self.intersections = {}  # node_id -> Intersection

    def optimize_intersection(self, node_id: str, ambulance_path: set) -> dict:
        intersection = self.intersections.get(node_id)
        if not intersection:
            return {}

        phases = {"N-S": ["N", "S"], "E-W": ["E", "W"]}

        best_phase = intersection.current_green_phase
        max_pressure = -float("inf")
        priority_override = False

        # Check for Ambulance Presence / Pre-emption
        if node_id in ambulance_path:
            priority_override = True
            # Simplification: Assume we know ambulance is coming from 'N'
            ambulance_approach = "N"
            for phase, directions in phases.items():
                if ambulance_approach in directions:
                    best_phase = phase
                    break
            return {
                "intersection_id": node_id,
                "phase": best_phase,
                "green_time": 60,  # Extended green
                "priority_override": True,
            }

        # Calculate Queue Dissipation Max Pressure
        # Formula: pressure_p = (queue_length / flow_rate) - downstream_pressure
        for phase, directions in phases.items():
            phase_queue = sum(intersection.queues[d] for d in directions)
            dissipation_time = phase_queue / intersection.flow_rate
            pressure = dissipation_time - intersection.downstream_pressure

            if pressure > max_pressure:
                max_pressure = pressure
                best_phase = phase

        return {
            "intersection_id": node_id,
            "phase": best_phase,
            "green_time": 30 + int(max_pressure),  # Adaptive timing
            "priority_override": False,
        }
