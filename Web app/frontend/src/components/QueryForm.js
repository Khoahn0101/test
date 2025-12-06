import React, { useState } from 'react';
import { FaSearch } from 'react-icons/fa';
import LoadingSpinner from './LoadingSpinner';
import AlertBox from './AlertBox';
import { useQueryDriver } from '../hooks/useQueryDriver';

// Use same hostname as frontend, port 8081 for backend API
const getApiBaseUrl = () => {
  if (process.env.REACT_APP_API_URL) {
    return process.env.REACT_APP_API_URL;
  }
  const hostname = window.location.hostname;
  return `http://${hostname}:8081`;
};
const API_BASE_URL = getApiBaseUrl();

// Format time: if > 60s, show as M:SS, otherwise show as seconds
const formatTime = (seconds) => {
  if (seconds >= 60) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  }
  return `${seconds.toFixed(1)}s`;
};

function QueryForm() {
  const [driverId, setDriverId] = useState('');
  const [expandedActions, setExpandedActions] = useState(new Set());
  const [filterMode, setFilterMode] = useState('all'); // 'all' or 'dangerous'
  const { loading, error, data: results, query } = useQueryDriver();

  const performQuery = async () => {
    if (!driverId.trim()) {
      return;
    }
    await query(driverId.trim());
    setExpandedActions(new Set()); // Reset expanded actions when new query
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    await performQuery();
  };

  const toggleActionFrames = (actionId) => {
    const newExpanded = new Set(expandedActions);
    if (newExpanded.has(actionId)) {
      newExpanded.delete(actionId);
    } else {
      newExpanded.add(actionId);
    }
    setExpandedActions(newExpanded);
  };

  return (
    <div className="card card-query">
      <div className="card-body query-card-body">
        {/* Search Input */}
        <form className="query-search" onSubmit={handleSubmit}>
          <div className="query-search-input">
            <FaSearch className="query-search-icon" />
            <input
              type="text"
              placeholder="Query Driver History"
              value={driverId}
              onChange={(e) => setDriverId(e.target.value)}
              disabled={loading}
              aria-label="Driver ID"
            />
          </div>
        </form>
        <p className="query-hint">Press Enter to search</p>

        {/* Error Message */}
        {error && <AlertBox type="error" message={error} />}

        {/* Loading State */}
        {loading && <LoadingSpinner message="Loading driver data..." />}

        {/* Results Display */}
        {results && (
          <div className="query-results">
            {/* Driver Info */}
            {results.driver && (() => {
              const dangerousClasses = [2, 3, 5, 6, 7, 9, 10];
              const allActions = results.actions.filter(a => a.confidence > 0.5);
              const dangerousActions = allActions.filter(a => dangerousClasses.includes(a.action_class_id));
              
              return (
                <div className="driver-info" style={{ 
                  padding: '1rem', 
                  backgroundColor: 'rgba(138, 43, 226, 0.1)', 
                  borderRadius: '8px',
                  marginBottom: '1rem'
                }}>
                  <h5 style={{ margin: '0 0 0.5rem 0', color: '#fff' }}>
                    Driver: {results.driver.driver_id}
                  </h5>
                  <p style={{ margin: 0, color: '#aaa', fontSize: '0.9rem' }}>
                    Total: {allActions.length} actions | <span style={{ color: '#dc3545' }}>⚠️ {dangerousActions.length} dangerous</span>
                  </p>
                </div>
              );
            })()}

            {/* Filter Buttons */}
            <div style={{ 
              display: 'flex', 
              gap: '0.5rem', 
              marginBottom: '1rem' 
            }}>
              <button
                onClick={() => setFilterMode('all')}
                style={{
                  flex: 1,
                  padding: '0.5rem 1rem',
                  backgroundColor: filterMode === 'all' ? '#28a745' : 'rgba(40, 167, 69, 0.2)',
                  color: '#fff',
                  border: filterMode === 'all' ? '2px solid #28a745' : '2px solid transparent',
                  borderRadius: '6px',
                  cursor: 'pointer',
                  fontWeight: filterMode === 'all' ? 'bold' : 'normal'
                }}
              >
                All Actions
              </button>
              <button
                onClick={() => setFilterMode('dangerous')}
                style={{
                  flex: 1,
                  padding: '0.5rem 1rem',
                  backgroundColor: filterMode === 'dangerous' ? '#dc3545' : 'rgba(220, 53, 69, 0.2)',
                  color: '#fff',
                  border: filterMode === 'dangerous' ? '2px solid #dc3545' : '2px solid transparent',
                  borderRadius: '6px',
                  cursor: 'pointer',
                  fontWeight: filterMode === 'dangerous' ? 'bold' : 'normal'
                }}
              >
                ⚠️ Dangerous Only
              </button>
            </div>

            {/* Actions List - Filter > 50% confidence */}
            {(() => {
              // Dangerous activity class IDs: Phone Call (2,3), Texting (5,6), Reaching Behind (7), Pick Up From Floor (9,10)
              const dangerousClasses = [2, 3, 5, 6, 7, 9, 10];
              let filteredActions = results.actions.filter(a => a.confidence > 0.5);
              
              // Apply filter mode
              if (filterMode === 'dangerous') {
                filteredActions = filteredActions.filter(a => dangerousClasses.includes(a.action_class_id));
              }
              
              if (filteredActions.length === 0) {
                const message = filterMode === 'dangerous' 
                  ? "No dangerous activities found" 
                  : "No significant actions found (confidence > 50%)";
                return <AlertBox type="info" message={message} />;
              }
              
              return (
                <div className="actions-list">
                  {filteredActions.map((action) => {
                    const isDangerous = dangerousClasses.includes(action.action_class_id);
                    
                    return (
                      <div 
                        key={action.action_id} 
                        className="action-item"
                        style={{
                          padding: '1rem',
                          marginBottom: '0.75rem',
                          backgroundColor: isDangerous ? 'rgba(220, 53, 69, 0.1)' : 'rgba(40, 167, 69, 0.1)',
                          borderRadius: '8px',
                          borderLeft: isDangerous ? '4px solid #dc3545' : '4px solid #28a745'
                        }}
                      >
                        {/* Action Header */}
                        <div style={{ 
                          display: 'flex', 
                          justifyContent: 'space-between', 
                          alignItems: 'flex-start',
                          marginBottom: '0.5rem'
                        }}>
                          <div style={{ flex: 1 }}>
                            <strong style={{ color: isDangerous ? '#dc3545' : '#28a745', fontSize: '1rem' }}>
                              {action.action_class}
                              {isDangerous && <span style={{ marginLeft: '0.5rem', fontSize: '0.85rem' }}>(Dangerous Activity)</span>}
                            </strong>
                            <div style={{ 
                              fontSize: '0.85rem', 
                              color: '#aaa', 
                              marginTop: '0.25rem' 
                            }}>
                              <div>Time: {formatTime(action.start_time)} - {formatTime(action.end_time)}</div>
                              <div>Date: {new Date(action.verified_at).toLocaleString()}</div>
                            </div>
                          </div>
                          {action.frames && action.frames.length > 0 && (
                            <button
                              className="btn btn-sm"
                              onClick={() => toggleActionFrames(action.action_id)}
                              style={{
                                backgroundColor: expandedActions.has(action.action_id) 
                                  ? 'rgba(138, 43, 226, 0.3)' 
                                  : 'rgba(138, 43, 226, 0.2)',
                                color: '#fff',
                                border: 'none',
                                padding: '0.25rem 0.75rem',
                                borderRadius: '4px',
                                cursor: 'pointer'
                              }}
                            >
                              {expandedActions.has(action.action_id) ? 'Hide' : 'Show'} Frames ({action.frames.length})
                            </button>
                          )}
                        </div>

                    {/* Frames Display */}
                    {expandedActions.has(action.action_id) && action.frames && action.frames.length > 0 && (
                      <div style={{ 
                        marginTop: '1rem', 
                        paddingTop: '1rem',
                        borderTop: '1px solid rgba(255, 255, 255, 0.1)'
                      }}>
                        <div style={{
                          display: 'grid',
                          gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))',
                          gap: '0.75rem'
                        }}>
                          {action.frames.map((frame, idx) => {
                            // Extract relative path from saved_frames folder
                            // e.g., "saved_frames/video_43/action_1.jpg" -> "video_43/action_1.jpg"
                            const pathParts = frame.path.split(/[/\\]/);
                            const savedFramesIdx = pathParts.findIndex(p => p === 'saved_frames');
                            const relativePath = savedFramesIdx !== -1 
                              ? pathParts.slice(savedFramesIdx + 1).join('/') 
                              : pathParts.slice(-2).join('/'); // fallback: take last 2 parts (video_XX/filename)
                            return (
                              <div 
                                key={idx} 
                                style={{
                                  backgroundColor: 'rgba(0, 0, 0, 0.3)',
                                  borderRadius: '4px',
                                  overflow: 'hidden'
                                }}
                              >
                                <img
                                  src={`${API_BASE_URL}/frames/${relativePath}`}
                                  alt={`Frame at ${frame.timestamp.toFixed(2)}s`}
                                  style={{
                                    width: '100%',
                                    height: 'auto',
                                    display: 'block'
                                  }}
                                  loading="lazy"
                                  onError={(e) => {
                                    e.target.src = 'data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" width="150" height="100"%3E%3Crect fill="%23333" width="150" height="100"/%3E%3Ctext fill="%23999" x="50%25" y="50%25" text-anchor="middle" dy=".3em"%3EImage not found%3C/text%3E%3C/svg%3E';
                                  }}
                                />
                                <p style={{
                                  margin: '0.25rem',
                                  fontSize: '0.75rem',
                                  color: '#aaa',
                                  textAlign: 'center'
                                }}>
                                  {frame.timestamp.toFixed(2)}s
                                </p>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                      </div>
                    );
                  })}
                </div>
              );
            })()}
          </div>
        )}
      </div>
    </div>
  );
}

export default QueryForm;
