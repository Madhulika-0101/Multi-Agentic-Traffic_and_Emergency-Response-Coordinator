const API_BASE = 'http://localhost:8000';

export const api = {
	triggerDetection: async (x, y) => {
		// Simulating the upload of frames + location click
		const response = await fetch(`${API_BASE}/detect`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({
				location: [x, y]
			})
		});
		return response.json();
	},

	assignAmbulance: async (ambulanceId, accidentId) => {
		const response = await fetch(`${API_BASE}/assign`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ ambulance_id: ambulanceId, accident_id: accidentId })
		});
		return response.json();
	},
	reportArrival: async (ambulanceId, accidentId) => {
		const response = await fetch(`${API_BASE}/arrival`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ ambulance_id: ambulanceId, accident_id: accidentId })
		});
		return response.json();
	}
};
