import React from 'react';

function LoadingSpinner({ size = 'medium', message }) {
  return (
    <div className={`spinner spinner-${size}`}>
      <div className="spinner-ring"></div>
      {message && <p>{message}</p>}
    </div>
  );
}

export default LoadingSpinner;

