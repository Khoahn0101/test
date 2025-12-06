import { useState, useCallback } from 'react';
import { queryDriver } from '../services/api';

export const useQueryDriver = () => {
  const [state, setState] = useState({
    loading: false,
    error: null,
    data: null,
  });

  const query = useCallback(async (driverId) => {
    if (!driverId.trim()) {
      setState((prev) => ({ ...prev, error: 'Please enter driver ID' }));
      return null;
    }

    setState({ loading: true, error: null, data: null });

    try {
      const result = await queryDriver(driverId.trim());
      setState({ loading: false, error: null, data: result });
      return result;
    } catch (err) {
      // Better error handling
      let errorMessage = 'Query failed';
      if (err.response) {
        // Server responded with error status
        if (err.response.status === 404) {
          errorMessage = `Driver ID "${driverId.trim()}" not found`;
        } else if (err.response.data?.detail) {
          errorMessage = err.response.data.detail;
        } else {
          errorMessage = `Request failed with status code ${err.response.status}`;
        }
      } else if (err.message) {
        errorMessage = err.message;
      }
      setState({ loading: false, error: errorMessage, data: null });
      return null;
    }
  }, []);

  return { ...state, query };
};

