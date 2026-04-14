import React from 'react';

export default function RouteMetrics({ route }) {
	if (!route || route.length === 0) return null;

	return (
		<div className="panel" style={{ marginTop: '1rem' }}>
			<h3>A* Route Metrics</h3>
			<div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem', fontSize: '0.9rem' }}>
				<div>
					<span style={{ color: 'var(--text-muted)' }}>Nodes Traversed</span>
					<div>{route.length} intersections</div>
				</div>
				<div>
					<span style={{ color: 'var(--text-muted)' }}>Signals Overridden</span>
					<div>{Math.max(0, route.length - 2)} pre-empted</div>
				</div>
			</div>
			<div style={{ marginTop: '1rem', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
				Max Pressure Heuristic applied. Traffic agent prioritizing throughput over delay along route path.
			</div>
		</div>
	);
}
