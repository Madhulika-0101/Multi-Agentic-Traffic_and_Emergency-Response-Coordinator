import React, { useRef, useEffect, useState, useMemo } from 'react';

const GRID_SIZE = 10;
const NODE_SPACING = 100;
const AMBULANCE_SPEED = 1.5; // Pixels per frame

export default function MapView({ ambulances = [], accidents = [], onMapClick, onArrival }) {
	const canvasRef = useRef(null);
	const [clickFeedback, setClickFeedback] = useState(null);
	const physicsState = useRef({});
	const intersectionQueues = useRef({});

	// Parses "node_1_2" to {x: 1, y: 2}
	const parseNode = (nodeId) => {
		if (!nodeId) return { x: 0, y: 0 };
		const parts = nodeId.split('_');
		return { x: parseInt(parts[1], 10), y: parseInt(parts[2], 10) };
	};

	// Randomly select 1/4 of intersections for traffic lights
	const signalNodes = useMemo(() => {
		const nodes = new Set();
		const targetSignals = Math.floor(81 / 4);
		while (nodes.size < targetSignals) {
			const rx = Math.floor(Math.random() * (GRID_SIZE - 1)) + 1;
			const ry = Math.floor(Math.random() * (GRID_SIZE - 1)) + 1;
			nodes.add(`node_${rx}_${ry}`);
		}
		return nodes;
	}, []);

	useEffect(() => {
		const canvas = canvasRef.current;
		if (!canvas) return;
		const ctx = canvas.getContext('2d');
		const width = canvas.width;
		const height = canvas.height;
		const cellW = width / GRID_SIZE;
		const cellH = height / GRID_SIZE;

		// Sync React props with internal physics state
		ambulances.forEach(amb => {
			if (!physicsState.current[amb.id]) {
				const { x, y } = parseNode(amb.position);
				physicsState.current[amb.id] = {
					px: x * cellW, py: y * cellH,
					pathIndex: 0, path: [], status: amb.status
				};
			}

			const state = physicsState.current[amb.id];

			if (amb.status === 'ASSIGNED' && amb.current_path && amb.current_path.length > 0 && state.path !== amb.current_path) {
				state.path = amb.current_path;
				state.pathIndex = 0;
				state.status = 'ASSIGNED';
				state.targetAccident = amb.assigned_accident_id;
			}

			if (amb.status === 'AVAILABLE') {
				const { x, y } = parseNode(amb.position);
				state.px = x * cellW;
				state.py = y * cellH;
				state.status = 'AVAILABLE';
				state.path = [];
			}
		});

		let animationFrameId;

		const render = () => {
			ctx.clearRect(0, 0, width, height);

			// 1. Draw Grid
			ctx.strokeStyle = '#334155'; ctx.lineWidth = 15; ctx.lineCap = 'square';
			for (let i = 0; i <= GRID_SIZE; i++) {
				ctx.beginPath(); ctx.moveTo(i * cellW, 0); ctx.lineTo(i * cellW, height); ctx.stroke();
				ctx.beginPath(); ctx.moveTo(0, i * cellH); ctx.lineTo(width, i * cellH); ctx.stroke();
			}

			// --- PRE-EMPTION LOGIC ---
			let ambulanceApproachingNode = null;
			let ambulanceAxis = null;

			Object.keys(physicsState.current).forEach(id => {
				const state = physicsState.current[id];
				if (state.status === 'ASSIGNED' && state.pathIndex < state.path.length - 1) {
					const currentNode = state.path[state.pathIndex];
					const nextNode = state.path[state.pathIndex + 1];
					const { x: cx, y: cy } = parseNode(currentNode);
					const { x: nx, y: ny } = parseNode(nextNode);

					const distToNext = Math.sqrt(Math.pow(state.px - nx * cellW, 2) + Math.pow(state.py - ny * cellH, 2));
					if (distToNext < 150) {
						ambulanceApproachingNode = nextNode;
						ambulanceAxis = (nx === cx) ? 'NS' : 'EW';
					}
				}
			});

			// 2. Draw Traffic Lights & Simulate Queues
			for (let i = 1; i < GRID_SIZE; i++) {
				for (let j = 1; j < GRID_SIZE; j++) {
					const currentNode = `node_${i}_${j}`;
					if (signalNodes.has(currentNode)) {
						const cx = i * cellW; const cy = j * cellH;

						if (!intersectionQueues.current[currentNode]) {
							intersectionQueues.current[currentNode] = { nsQueue: Math.random() * 10, ewQueue: Math.random() * 10, lastFlip: Date.now() };
						}
						const q = intersectionQueues.current[currentNode];

						q.nsQueue += 0.02; q.ewQueue += 0.02;

						let isNSGreen = q.nsQueue > q.ewQueue;
						if (Date.now() - q.lastFlip > 3000) {
							if (isNSGreen) q.nsQueue = 0; else q.ewQueue = 0;
							q.lastFlip = Date.now();
						}

						// OVERRIDE: Force green for approaching ambulance
						if (currentNode === ambulanceApproachingNode) {
							isNSGreen = (ambulanceAxis === 'NS');
						}

						const nsState = isNSGreen ? 'GREEN' : 'RED';
						const ewState = !isNSGreen ? 'GREEN' : 'RED';

						// Draw Queue visualizers (grey dots)
						ctx.fillStyle = '#94a3b8';
						if (q.nsQueue > 3) { ctx.beginPath(); ctx.arc(cx, cy - 25, 3, 0, Math.PI * 2); ctx.fill(); }
						if (q.ewQueue > 3) { ctx.beginPath(); ctx.arc(cx - 25, cy, 3, 0, Math.PI * 2); ctx.fill(); }

						drawTrafficLight(ctx, cx - 12, cy - 22, nsState);
						drawTrafficLight(ctx, cx + 12, cy + 22, nsState);
						drawTrafficLight(ctx, cx - 22, cy + 12, ewState);
						drawTrafficLight(ctx, cx + 22, cy - 12, ewState);
					}
				}
			}

			// 3. Process Movement
			Object.keys(physicsState.current).forEach(id => {
				const state = physicsState.current[id];

				if (state.status === 'ASSIGNED' && state.path.length > 0) {
					// Draw Route Line
					ctx.strokeStyle = 'rgba(59, 130, 246, 0.5)';
					ctx.lineWidth = 8;
					ctx.beginPath();
					ctx.moveTo(state.px, state.py);
					for (let k = state.pathIndex + 1; k < state.path.length; k++) {
						const { x, y } = parseNode(state.path[k]);
						ctx.lineTo(x * cellW, y * cellH);
					}
					ctx.stroke();

					// Movement
					if (state.pathIndex < state.path.length - 1) {
						const nextNode = state.path[state.pathIndex + 1];
						const { x: nx, y: ny } = parseNode(nextNode);
						const tx = nx * cellW; const ty = ny * cellH;

						const dx = tx - state.px; const dy = ty - state.py;
						const dist = Math.sqrt(dx * dx + dy * dy);

						// Because lights auto-sync, it never stops driving
						if (dist < AMBULANCE_SPEED) {
							state.px = tx; state.py = ty; state.pathIndex++;
							if (state.pathIndex >= state.path.length - 1) {
								state.status = 'ARRIVED';
								if (onArrival) onArrival(id, state.targetAccident);
							}
						} else {
							state.px += (dx / dist) * AMBULANCE_SPEED;
							state.py += (dy / dist) * AMBULANCE_SPEED;
						}
					}
				}

				// Render Ambulance & Siren
				ctx.fillStyle = state.status === 'AVAILABLE' ? '#22c55e' : '#3b82f6';
				ctx.fillRect(state.px - 12, state.py - 12, 24, 24);
				ctx.fillStyle = Date.now() % 500 > 250 ? '#ef4444' : '#ffffff';
				ctx.beginPath(); ctx.arc(state.px, state.py, 4, 0, Math.PI * 2); ctx.fill();
			});

			// 4. Draw Accidents
			accidents.forEach(acc => {
				if (!acc.location) return;
				const px = (acc.location[0] / NODE_SPACING) * cellW;
				const py = (acc.location[1] / NODE_SPACING) * cellH;
				const pulse = Math.abs(Math.sin(Date.now() / 300)) * 5;
				ctx.fillStyle = 'rgba(239, 68, 68, 0.4)';
				ctx.beginPath(); ctx.arc(px, py, 12 + pulse, 0, Math.PI * 2); ctx.fill();
				ctx.fillStyle = '#ef4444';
				ctx.beginPath(); ctx.arc(px, py, 8, 0, Math.PI * 2); ctx.fill();
			});

			// Click Ring Animation
			if (clickFeedback) {
				ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 3; ctx.beginPath();
				ctx.arc(clickFeedback.x, clickFeedback.y, clickFeedback.radius, 0, Math.PI * 2); ctx.stroke();
				clickFeedback.radius += 2;
				if (clickFeedback.radius > 30) setClickFeedback(null);
			}

			animationFrameId = requestAnimationFrame(render);
		};

		render();
		return () => cancelAnimationFrame(animationFrameId);
	}, [ambulances, accidents, clickFeedback, signalNodes, onArrival]);

	// Helper Functions (Inside component, outside of render loop)
	const drawTrafficLight = (ctx, x, y, activeColor) => {
		const w = 8, h = 20;
		ctx.fillStyle = '#1e293b'; ctx.fillRect(x - w / 2, y - h / 2, w, h);
		const drawBulb = (by, color, isActive) => {
			ctx.fillStyle = isActive ? color : '#333333';
			ctx.beginPath(); ctx.arc(x, y + by, 2.5, 0, Math.PI * 2); ctx.fill();
			if (isActive) { ctx.shadowColor = color; ctx.shadowBlur = 4; ctx.fill(); ctx.shadowBlur = 0; }
		};
		drawBulb(-6, '#ef4444', activeColor === 'RED');
		drawBulb(0, '#eab308', activeColor === 'YELLOW');
		drawBulb(6, '#22c55e', activeColor === 'GREEN');
	};

	const handleClick = (e) => {
		const rect = e.target.getBoundingClientRect();
		const cssX = e.clientX - rect.left; const cssY = e.clientY - rect.top;
		const simX = (cssX / rect.width) * (GRID_SIZE * NODE_SPACING);
		const simY = (cssY / rect.height) * (GRID_SIZE * NODE_SPACING);

		const internalClickX = (cssX / rect.width) * canvasRef.current.width;
		const internalClickY = (cssY / rect.height) * canvasRef.current.height;
		setClickFeedback({ x: internalClickX, y: internalClickY, radius: 5 });

		if (onMapClick) onMapClick(simX, simY);
	};

	return (
		<div className="panel" style={{ padding: 0, overflow: 'hidden', position: 'relative' }}>
			<canvas ref={canvasRef} width={1000} height={1000}
				style={{ width: '100%', height: '100%', cursor: 'crosshair', display: 'block', touchAction: 'none' }}
				onClick={handleClick}
			/>
		</div>
	);
}
