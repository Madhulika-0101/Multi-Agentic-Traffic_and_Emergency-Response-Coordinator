import heapq
import math


class RoutingEngine:
    def __init__(self, graph_nodes, graph_edges):
        self.nodes = graph_nodes  # dict: id -> (x, y)
        self.edges = graph_edges  # dict: u -> list of (v, base_distance, direction)

    def _heuristic(self, node_a, node_b):
        (x1, y1) = self.nodes[node_a]
        (x2, y2) = self.nodes[node_b]
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    def compute_path(self, start_node: str, end_node: str, traffic_agent) -> list:
        # A* Implementation
        open_set = []
        heapq.heappush(open_set, (0, start_node))
        came_from = {}

        g_score = {node: float("inf") for node in self.nodes}
        g_score[start_node] = 0

        f_score = {node: float("inf") for node in self.nodes}
        f_score[start_node] = self._heuristic(start_node, end_node)

        while open_set:
            current = heapq.heappop(open_set)[1]

            if current == end_node:
                return self._reconstruct_path(came_from, current)

            for neighbor, base_dist, direction in self.edges.get(current, []):
                # Calculate dynamic weight
                # weight = distance + turn_penalty + signal_penalty
                turn_penalty = 0  # Simplified: Assuming straight for now
                signal_penalty = 0

                # Interrogate Traffic Agent for signal delay
                signal_status = traffic_agent.optimize_intersection(neighbor, set())
                if (
                    signal_status
                    and signal_status.get("phase") != "direction_of_travel"
                ):
                    # Penalty based on queue pressure
                    signal_penalty = 15  # Seconds

                tentative_g_score = (
                    g_score[current] + base_dist + turn_penalty + signal_penalty
                )

                if tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + self._heuristic(
                        neighbor, end_node
                    )
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

        return []  # Path not found

    def _reconstruct_path(self, came_from, current):
        total_path = [current]
        while current in came_from:
            current = came_from[current]
            total_path.insert(0, current)
        return total_path
