import axios from 'axios';

// Backend FastAPI server - use same hostname as frontend, port 8081
// This allows access from any machine (not just localhost)
const getApiBaseUrl = () => {
  if (process.env.REACT_APP_API_URL) {
    return process.env.REACT_APP_API_URL;
  }
  // Use the same hostname as the frontend, but port 8081
  const hostname = window.location.hostname;
  return `http://${hostname}:8081`;
};
const API_BASE_URL = getApiBaseUrl();

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  // Feature extraction + AMA có thể hơi lâu, tăng timeout lên 2 phút
  timeout: 600000,
});

// Request interceptor for logging
apiClient.interceptors.request.use(
  (config) => {
    console.log(`[API] ${config.method?.toUpperCase()} ${config.url}`);
    return config;
  },
  (error) => Promise.reject(error)
);

// Response interceptor for error handling
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    const message = error.response?.data?.detail || error.message || 'Unknown error';
    console.error(`[API Error]`, message);
    return Promise.reject(error);
  }
);

// Upload raw video (backend will run feature extraction + AMA later)
export const uploadVideo = async (driverId, driverName, videoFile) => {
  const formData = new FormData();
  formData.append('driver_id', driverId);
  formData.append('driver_name', driverName);
  formData.append('video', videoFile);

  const response = await apiClient.post('/api/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });

  return response.data;
};

// Verify actions: run full pipeline (feature_model + ama_model)
export const verifyActions = async (
  videoId,
  featureModel = 'vitb',
  amaModel = 'vitb_identity'
) => {
  const formData = new FormData();
  formData.append('feature_model', featureModel);
  formData.append('ama_model', amaModel);
  
  const response = await apiClient.post(`/api/verify/${videoId}`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
};

export const queryDriver = async (driverId) => {
  const response = await apiClient.get(`/api/query/${driverId}`);
  return response.data;
};

export const getFrames = async (actionId) => {
  const response = await apiClient.get(`/api/frames/${actionId}`);
  return response.data;
};

export default apiClient;

