const API_BASE = 'http://localhost:8000';

export const api = {
	triggerDetection: async (x, y, videoFile) => {
		const formData = new FormData();
		formData.append('location_x', x);
		formData.append('location_y', y);
		formData.append('video', videoFile); // Attach the user's video

		const response = await fetch(`${API_BASE}/detect`, {
			method: 'POST',
			body: formData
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
