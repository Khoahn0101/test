import React from 'react';

function AlertBox({ type, title, message, onClose }) {
  return (
    <div className={`alert alert-${type}`} role="alert">
      <div style={{ flex: 1 }}>
        {title && <h5>{title}</h5>}
        <p>{message}</p>
      </div>
      {onClose && (
        <button className="alert-close" onClick={onClose} aria-label="Close alert">
          ✕
        </button>
      )}
    </div>
  );
}

export default AlertBox;

