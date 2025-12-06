import { useState, useCallback } from 'react';
import { verifyActions } from '../services/api';

export const useVerifyActions = () => {
  const [state, setState] = useState({
    loading: false,
    error: null,
    data: null,
  });

  const verify = useCallback(async (videoId, featureModel = 'vitb', amaModel = 'vitb_identity') => {
    setState({ loading: true, error: null, data: null });

    try {
      const result = await verifyActions(videoId, featureModel, amaModel);
      setState({ loading: false, error: null, data: result });
      return result;
    } catch (err) {
      const error = err instanceof Error ? err.message : 'Verification failed';
      setState({ loading: false, error, data: null });
      return null;
    }
  }, []);

  return { ...state, verify };
};

