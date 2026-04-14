import React from 'react';

export default function AccidentPanel({ accidents, selectedAccident, onSelect }) {
	return (
		<div className="panel">
			<h2>🚨 Active Incidents</h2>
			<p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
				Click the map to simulate YOLOv8 ONNX accident detection.
			</p>

			{accidents.map(acc => (
				<div
					key={acc.event_id}
					className={`list-item ${selectedAccident === acc.event_id ? 'selected' : ''}`}
					onClick={() => onSelect(acc.event_id)}
				>
					<div style={{ display: 'flex', justifyContent: 'space-between' }}>
						<strong>Event: {acc.event_id.split('-')[0]}</strong>
						<span className="badge available">Active</span>
					</div>
					<div style={{ fontSize: '0.8rem', marginTop: '0.5rem' }}>
						Conf: {(acc.confidence * 100).toFixed(1)}% | Loc: [{acc.location[0].toFixed(0)}, {acc.location[1].toFixed(0)}]
					</div>
				</div>
			))}
			{accidents.length === 0 && <p style={{ color: 'var(--text-muted)' }}>No active accidents.</p>}
		</div>
	);
}
