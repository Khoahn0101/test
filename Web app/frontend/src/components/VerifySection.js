import React, { useState } from 'react';
import { FaCheckCircle, FaPlay } from 'react-icons/fa';
import LoadingSpinner from './LoadingSpinner';
import AlertBox from './AlertBox';
import { useVerifyActions } from '../hooks/useVerifyActions';

// Format time: if > 60s, show as M:SS, otherwise show as seconds
const formatTime = (seconds) => {
  if (seconds >= 60) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  }
  return `${seconds.toFixed(1)}s`;
};

function VerifySection({ videoId }) {
  const [featureModel, setFeatureModel] = useState('vitb');
  const [amaModel, setAmaModel] = useState('vitb_identity');
  const { loading, error, data: verifyData, verify } = useVerifyActions();

  const handleVerify = async () => {
    await verify(videoId, featureModel, amaModel);
  };

  return (
    <div className="card">
      <div className="card-header">
        <FaCheckCircle style={{ marginRight: '0.5rem' }} />
        Verify Actions
      </div>
      <div className="card-body">
        {error && <AlertBox type="error" message={error} />}

        {loading ? (
          <LoadingSpinner message="Processing video... This may take a few minutes." />
        ) : (
          <>
            <div className="form-group">
              <label htmlFor="feature-model-select" className="form-label">
                Feature Extraction Model (VideoMAE)
              </label>
              <select
                id="feature-model-select"
                className="form-control"
                value={featureModel}
                onChange={(e) => {
                  const backbone = e.target.value;
                  setFeatureModel(backbone);
                  // reset amaModel to a compatible default
                  if (backbone === 'vitb' && !amaModel.startsWith('vitb')) {
                    setAmaModel('vitb_identity');
                  } else if (backbone === 'vitg' && !amaModel.startsWith('vitg')) {
                    setAmaModel('vitg_identity');
                  }
                }}
                disabled={loading}
              >
                <option value="vitb">ViT-Base</option>
                <option value="vitg">ViT-Giant</option>
              </select>
            </div>

            <div className="form-group">
              <label htmlFor="ama-model-select" className="form-label">
                AMA Model (Neck)
              </label>
              <select
                id="ama-model-select"
                className="form-control"
                value={amaModel}
                onChange={(e) => setAmaModel(e.target.value)}
                disabled={loading}
              >
                <optgroup label="ViT-Base">
                  <option value="vitb_identity">ViT-B Identity</option>
                  <option value="vitb_sppf">ViT-B SPPF</option>
                </optgroup>
                <optgroup label="ViT-Giant">
                  <option value="vitg_identity">ViT-G Identity</option>
                  <option value="vitg_sppf">ViT-G SPPF</option>
                </optgroup>
              </select>
              <small className="form-text text-muted">
                Backbone của AMA phải khớp với backbone của feature model.
              </small>
            </div>
            
            <p>Video uploaded successfully. Click below to analyze driver actions.</p>
            <button className="btn btn-primary btn-lg" onClick={handleVerify} disabled={loading}>
              <FaPlay style={{ marginRight: '0.5rem' }} />
              {loading ? 'Processing...' : 'Verify Actions'}
            </button>
          </>
        )}

        {verifyData?.success && (
          <AlertBox type="success" title="Analysis Complete!" message={`Detected ${verifyData.num_actions} actions`} />
        )}

        {verifyData?.actions && verifyData.actions.length > 0 && (() => {
          // Dangerous activity class IDs: Phone Call (2,3), Texting (5,6), Reaching Behind (7), Pick Up From Floor (9,10)
          const dangerousClasses = [2, 3, 5, 6, 7, 9, 10];
          
          // Filter actions with confidence > 50%
          const filteredActions = verifyData.actions.filter(action => {
            const score = action.score || action.confidence || 0;
            return score > 0.5;
          });
          
          if (filteredActions.length === 0) {
            return (
              <div className="action-result">
                <p style={{ color: '#aaa', textAlign: 'center' }}>No significant actions detected (confidence &gt; 50%)</p>
              </div>
            );
          }
          
          return (
            <div className="action-result">
              <h6>Detected Actions:</h6>
              {filteredActions.map((action, idx) => {
                const classId = action.action_class_id ?? action.label;
                const isDangerous = dangerousClasses.includes(classId);
                
                return (
                  <div 
                    key={idx} 
                    className="action-result-card"
                    style={{
                      marginBottom: '0.5rem',
                      borderLeft: isDangerous ? '4px solid #dc3545' : '4px solid #28a745',
                      backgroundColor: isDangerous ? 'rgba(220, 53, 69, 0.1)' : 'rgba(40, 167, 69, 0.1)'
                    }}
                  >
                    <div className="action-result-header">
                      <strong 
                        className="action-class" 
                        style={{ color: isDangerous ? '#dc3545' : '#28a745' }}
                      >
                        {action.action_class || `Class ${action.label}`}
                        {isDangerous && <span style={{ marginLeft: '0.5rem', fontSize: '0.85rem' }}>(Dangerous Activity)</span>}
                      </strong>
                    </div>
                    <div className="action-result-time">
                      Time: {formatTime(action['t-start'] || action.start_time)} - {formatTime(action['t-end'] || action.end_time)}
                    </div>
                  </div>
                );
              })}
            </div>
          );
        })()}
      </div>
    </div>
  );
}

export default VerifySection;
