import React, { useState } from 'react';
import { useSimulation } from '../hooks/useSimulation';
import MapView from '../components/MapView';
import AccidentPanel from '../components/AccidentPanel';
import AmbulancePanel from '../components/AmbulancePanel';
import RouteMetrics from '../components/RouteMetrics';

export default function Dashboard() {
	const {
		ambulances,
		accidents,
		activeRoute,
		handleMapClick,
		handleAssignment,
		handleArrival
	} = useSimulation();

	const [selectedAccident, setSelectedAccident] = useState(null);
	const [selectedAmbulance, setSelectedAmbulance] = useState(null);
	const [videoFile, setVideoFile] = useState(null);

	const executeAssignment = () => {
		if (selectedAmbulance && selectedAccident) {
			handleAssignment(selectedAmbulance, selectedAccident);
			setSelectedAccident(null);
			setSelectedAmbulance(null);
		}
	};

	const isAssignmentReady = selectedAccident &&
		selectedAmbulance &&
		ambulances.find(a => a.id === selectedAmbulance)?.status === 'AVAILABLE';

	return (
		<div className="dashboard-container">
			<div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
				<AccidentPanel
					accidents={accidents}
					selectedAccident={selectedAccident}
					onSelect={setSelectedAccident}
					onFileChange={setVideoFile}
				/>
			</div>

			<MapView
				ambulances={ambulances}
				accidents={accidents}
				onMapClick={handleMapClick}
				onMapClick={(x, y) => handleMapClick(x, y, videoFile)}
				onArrival={handleArrival}
			/>

			<div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
				<AmbulancePanel
					ambulances={ambulances}
					selectedAmbulance={selectedAmbulance}
					onSelect={setSelectedAmbulance}
					onAssign={executeAssignment}
					assignmentReady={isAssignmentReady}
				/>
				<RouteMetrics route={activeRoute} />
			</div>
		</div>
	);
}
