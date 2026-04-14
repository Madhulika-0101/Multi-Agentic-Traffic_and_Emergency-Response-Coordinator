import React from 'react';

export default function AmbulancePanel({ ambulances, selectedAmbulance, onSelect, onAssign, assignmentReady }) {
	return (
		<div className="panel">
			<h2>🚑 Fleet Status</h2>
			{ambulances.map(amb => (
				<div
					key={amb.id}
					className={`list-item ${selectedAmbulance === amb.id ? 'selected' : ''}`}
					onClick={() => onSelect(amb.id)}
				>
					<div style={{ display: 'flex', justifyContent: 'space-between' }}>
						<strong>{amb.id}</strong>
						<span className={`badge ${amb.status.toLowerCase()}`}>{amb.status}</span>
					</div>
					<div style={{ fontSize: '0.8rem', marginTop: '0.5rem' }}>
						Position: {amb.position}
					</div>
				</div>
			))}

			<div style={{ marginTop: 'auto', paddingTop: '1rem', borderTop: '1px solid var(--border-color)' }}>
				<button
					className="btn"
					disabled={!assignmentReady}
					onClick={onAssign}
				>
					Assign Selected Units
				</button>
			</div>
		</div>
	);
}
