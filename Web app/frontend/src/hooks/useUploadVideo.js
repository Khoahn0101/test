import { useState, useCallback } from 'react';
import { uploadVideo } from '../services/api';

// Hook for uploading raw videos (backend will extract features)
export const useUploadVideo = () => {
  const [state, setState] = useState({
    loading: false,
    error: null,
    success: false,
    videoId: null,
    progress: 0,
  });

  const upload = useCallback(async (driverId, driverName, videoFile) => {
    if (!driverId.trim()) {
      setState((prev) => ({ ...prev, error: 'Please enter driver ID' }));
      return null;
    }

    if (!driverName.trim()) {
      setState((prev) => ({ ...prev, error: 'Please enter driver name' }));
      return null;
    }

    if (!videoFile) {
      setState((prev) => ({ ...prev, error: 'Please select a video file' }));
      return null;
    }

    // Validate file size (500MB max)
    const MAX_SIZE = 500 * 1024 * 1024;
    if (videoFile.size > MAX_SIZE) {
      setState((prev) => ({
        ...prev,
        error: `File too large. Maximum: ${MAX_SIZE / (1024 * 1024)}MB`,
      }));
      return null;
    }

    // Validate video mime type
    const ALLOWED_TYPES = ['video/mp4', 'video/x-msvideo', 'video/quicktime', 'video/x-matroska'];
    if (!ALLOWED_TYPES.includes(videoFile.type)) {
      setState((prev) => ({
        ...prev,
        error: 'Invalid video format. Allowed: MP4, AVI, MOV, MKV',
      }));
      return null;
    }

    setState({ loading: true, error: null, success: false, videoId: null, progress: 0 });

    try {
      const result = await uploadVideo(driverId, driverName, videoFile);
      setState({
        loading: false,
        error: null,
        success: result.success,
        videoId: result.video_id,
        progress: 100,
      });
      return result;
    } catch (err) {
      const error = err instanceof Error ? err.message : 'Upload failed';
      setState({ loading: false, error, success: false, videoId: null, progress: 0 });
      return null;
    }
  }, []);

  const reset = useCallback(() => {
    setState({
      loading: false,
      error: null,
      success: false,
      videoId: null,
      progress: 0,
    });
  }, []);

  return { ...state, upload, reset };
};

