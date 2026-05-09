import React from 'react';

export default function AccidentPanel({ accidents, selectedAccident, onSelect, onFileChange }) {
	return (
		<div className="panel">
			<h2>🚨 Active Incidents</h2>

			{/* NEW: File Upload Input */}
			<div style={{ marginBottom: '1rem', padding: '1rem', background: 'var(--bg-dark)', borderRadius: '6px' }}>
				<label style={{ display: 'block', fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.5rem' }}>
					1. Upload Dashcam / CCTV Video (.mp4)
				</label>
				<input
					type="file"
					accept="video/mp4,video/*"
					onChange={(e) => onFileChange(e.target.files[0])}
					style={{ fontSize: '0.8rem', color: 'var(--text-main)', width: '100%' }}
				/>
				<label style={{ display: 'block', fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.5rem' }}>
					2. Click Map to simulate accident location.
				</label>
			</div>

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
					<div style={{ fontSize: '0.8rem', margin: '0.5rem 0' }}>
						Max Confidence: {(acc.confidence * 100).toFixed(1)}%
					</div>

					{/* NEW: Processed Video Player */}
					{acc.frames && acc.frames[0] && (
						<video
							src={acc.frames[0]}
							autoPlay
							loop
							muted
							controls
							style={{ width: '100%', borderRadius: '4px', border: '1px solid var(--border-color)', marginTop: '0.5rem' }}
						/>
					)}
				</div>
			))}
			{accidents.length === 0 && <p style={{ color: 'var(--text-muted)' }}>No active accidents.</p>}
		</div>
	);
}
