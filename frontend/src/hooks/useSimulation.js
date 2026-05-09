import { useState, useEffect, useCallback } from 'react';
import { api } from '../services/api';

export const useSimulation = () => {
	const [ambulances, setAmbulances] = useState([
		{ id: "AMB-001", position: "node_1_1", status: "AVAILABLE", current_path: [], assigned_accident_id: null },
		{ id: "AMB-002", position: "node_8_8", status: "AVAILABLE", current_path: [], assigned_accident_id: null }
	]);
	const [accidents, setAccidents] = useState([]);
	const [activeRoute, setActiveRoute] = useState([]); // Needed for the Metrics UI

	useEffect(() => {
		const ws = new WebSocket("ws://localhost:8000/ws/simulation");

		ws.onopen = () => console.log("Connected to Simulation Coordinator");

		ws.onmessage = (event) => {
			const msg = JSON.parse(event.data);

			if (msg.type === "NEW_ACCIDENT") {
				setAccidents(prev => [...prev, msg.data]);
			}
			else if (msg.type === "AMBULANCE_ASSIGNED") {
				const { ambulance_id, accident_id, path, status } = msg.data;
				setActiveRoute(path);
				setAmbulances(prev => prev.map(a =>
					a.id === ambulance_id ? {
						...a,
						status,
						current_path: path,
						assigned_accident_id: accident_id
					} : a
				));
			}
		};

		return () => ws.close();
	}, []);

	const handleMapClick = async (x, y, videoFile) => {
		if (!videoFile) {
			alert("Please upload a video file first!");
			return;
		}
		await api.triggerDetection(x, y, videoFile);
	};

	const handleAssignment = async (ambId, accId) => {
		await api.assignAmbulance(ambId, accId);
	};

	// Triggered by the MapView when the animation physically reaches the target
	const handleArrival = useCallback(async (ambulanceId, accidentId) => {
		console.log(`🏁 [Simulation] ${ambulanceId} arrived at incident ${accidentId}`);

		// 1. Tell the backend to free the ambulance!
		await api.reportArrival(ambulanceId, accidentId);

		// 2. Update local UI state
		setActiveRoute([]);
		setAccidents(prev => prev.filter(acc => acc.event_id !== accidentId));

		setAmbulances(prev => prev.map(a => {
			if (a.id === ambulanceId) {
				const newPosition = a.current_path[a.current_path.length - 1] || a.position;
				return {
					...a,
					status: 'AVAILABLE',
					position: newPosition,
					current_path: [],
					assigned_accident_id: null
				};
			}
			return a;
		}));
	}, []);
	return { ambulances, accidents, activeRoute, handleMapClick, handleAssignment, handleArrival };
};
