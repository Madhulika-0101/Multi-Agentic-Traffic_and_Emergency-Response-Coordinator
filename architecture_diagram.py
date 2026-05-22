import graphviz


def generate_architecture_diagram():
    # Initialize a directed graph with global styling
    dot = graphviz.Digraph(
        name="SystemArchitecture",
        format="png",
        engine="dot",
        graph_attr={
            "rankdir": "LR",
            "fontname": "Helvetica, Arial, sans-serif",
            "fontsize": "12",
            "splines": "ortho",
            "nodesep": "0.6",
            "ranksep": "0.8",
            "dpi": "300",  # High resolution for reports
        },
        node_attr={
            "fontname": "Helvetica, Arial, sans-serif",
            "fontsize": "11",
            "shape": "box",
            "style": "filled, rounded",
            "fillcolor": "#F4F4F9",
            "color": "#333333",
            "penwidth": "1.5",
        },
        edge_attr={
            "fontname": "Helvetica, Arial, sans-serif",
            "fontsize": "10",
            "color": "#555555",
            "penwidth": "1.2",
            "arrowsize": "0.8",
        },
    )

    # 1. Frontend / UI Layer Cluster
    with dot.subgraph(name="cluster_frontend") as c:
        c.attr(
            label="Client / UI Layer",
            fontname="Helvetica-Bold",
            fontsize="13",
            style="dashed",
            color="#888888",
            bgcolor="#FAFAFA",
        )
        c.node("ReactUI", "React Dashboard\n(Simulation View)", fillcolor="#E1F5FE")
        c.node(
            "WebSockets", "WebSocket Manager\n(Real-time State)", fillcolor="#E1F5FE"
        )

    # 2. FastAPI Backend Layer Cluster
    with dot.subgraph(name="cluster_backend") as c:
        c.attr(
            label="FastAPI Backend Layer",
            fontname="Helvetica-Bold",
            fontsize="13",
            style="dashed",
            color="#888888",
            bgcolor="#FAFAFA",
        )
        c.node(
            "Endpoints",
            "REST API Endpoints\n(/detect, /assign, /arrival)",
            fillcolor="#FFF9C4",
        )
        c.node(
            "Coordinator",
            "Coordinator Agent\n(Global State Manager)",
            fillcolor="#FFF9C4",
            shape="cylinder",
        )

    # 3. AI & Algorithmic Layer Cluster
    with dot.subgraph(name="cluster_ai") as c:
        c.attr(
            label="Intelligence & Algorithm Layer",
            fontname="Helvetica-Bold",
            fontsize="13",
            style="dashed",
            color="#888888",
            bgcolor="#FAFAFA",
        )
        c.node(
            "YOLO", "YOLOv8 Detection Agent\n(PyTorch / OpenCV)", fillcolor="#E8F5E9"
        )
        c.node(
            "AStar", "A* Routing Engine\n(Dynamic Graph Search)", fillcolor="#FCE4EC"
        )
        c.node(
            "MaxPressure",
            "Traffic Optimization Agent\n(Queue Dissipation Math)",
            fillcolor="#FCE4EC",
        )

    # Graph Data Component (Standalone)
    dot.node(
        "GraphData",
        "Cartesian Topo-Graph\n(11x11 Node Grid)",
        shape="folder",
        fillcolor="#EFEBE9",
    )

    # --- Define Edges & Data Flows ---

    # UI to Backend
    dot.edge("ReactUI", "Endpoints", label=" HTTP POST\n(Video / Commands)")
    dot.edge("ReactUI", "WebSockets", label=" ws:// sync", dir="both")
    dot.edge("WebSockets", "Coordinator", label=" Broadcast", dir="both")

    # Endpoints to Agents
    dot.edge("Endpoints", "YOLO", label=" Input Video\n& Coordinates")
    dot.edge("Endpoints", "Coordinator", label=" Trigger Events")

    # AI to Backend
    dot.edge("YOLO", "Coordinator", label=" AccidentEvent\n(Boxes, Confidence)")

    # Internal Routing and Traffic Logic
    dot.edge("Coordinator", "AStar", label=" Start/Target\nNode IDs")
    dot.edge("AStar", "MaxPressure", label=" Interrogate\nSignal Delay", dir="both")
    dot.edge("AStar", "Coordinator", label=" Return Optimal\nPath (List[nodes])")

    # Traffic Overrides
    dot.edge("Coordinator", "MaxPressure", label=" Pre-empt Signal\n(Ambulance Path)")
    dot.edge("Coordinator", "GraphData", label=" Read/Write State", dir="both")

    # Render and output
    output_filename = "system_architecture_diagram"
    try:
        dot.render(output_filename, view=False, cleanup=False)
        print(f"Success! Diagram generated: {output_filename}.png")
    except Exception as e:
        print(
            f"Error rendering diagram. Make sure Graphviz is installed on your system.\nDetails: {e}"
        )


if __name__ == "__main__":
    generate_architecture_diagram()
