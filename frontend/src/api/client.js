const API_BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) message = data.detail;
    } catch {
      // ignore json parse failure
    }
    throw new Error(message);
  }
  return res.json();
}

export const api = {
  getHealth: () => request('/health'),
  getDashboard: () => request('/dashboard'),
  getComplexityPreview: (variant) => request(`/complexity-preview?variant=${encodeURIComponent(variant)}`),
  startTraining: (payload) =>
    request('/train', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getTrainingStatus: () => request('/train/status'),
  getSamples: (limit = 20) => request(`/samples?limit=${limit}`),
  predictSample: (sampleIndex, temperature = 4.0) =>
    request('/predict/sample', {
      method: 'POST',
      body: JSON.stringify({ sample_index: sampleIndex, temperature }),
    }),
  predictPixels: (pixels, temperature = 4.0) =>
    request('/predict/pixels', {
      method: 'POST',
      body: JSON.stringify({ pixels, temperature }),
    }),
};
