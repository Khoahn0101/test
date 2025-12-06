import React, { useState } from 'react';
import FileUploadDropZone from './FileUploadDropZone';
import AlertBox from './AlertBox';
import { useUploadVideo } from '../hooks/useUploadVideo';

function UploadForm({ onSuccess, onError, onVideoSelect }) {
  const [driverId, setDriverId] = useState('');
  const [selectedFile, setSelectedFile] = useState(null);
  const { loading, error, success, videoId, upload, reset } = useUploadVideo();

  const updateVideo = (file) => {
    setSelectedFile(file);
    onVideoSelect?.(file);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!selectedFile || !driverId) return;

    // Use driverId as driverName (simplified)
    const result = await upload(driverId, driverId, selectedFile);
    if (result?.success) {
      const uploadedFile = selectedFile;
      
      reset();
      setSelectedFile(null);
      setDriverId('');
      
      onSuccess(result.video_id, uploadedFile);
      onVideoSelect?.(uploadedFile);
    } else {
      onError(error || 'Upload failed');
    }
  };

  return (
    <div className="card">
      <div className="card-body">
        {error && <AlertBox type="error" message={error} onClose={() => reset()} />}
        {success && videoId && (
          <AlertBox type="success" title="Success!" message={`Video uploaded successfully (ID: ${videoId})`} />
        )}

        <form onSubmit={handleSubmit} className="upload-form">
          <div className="form-group">
            <label htmlFor="driver-id" className="form-label">
              Driver ID
            </label>
            <input
              id="driver-id"
              type="text"
              className="form-control"
              value={driverId}
              onChange={(e) => setDriverId(e.target.value)}
              disabled={loading}
              placeholder="e.g., DRV001"
              required
            />
          </div>

          <div className="form-group">
            <label className="form-label">Video File</label>
            <FileUploadDropZone
              onFileSelect={(file) => updateVideo(file)}
              disabled={loading}
              accept="video/*"
            />
            {selectedFile && (
              <div className="file-info">
                <p>{selectedFile.name}</p>
                <p className="file-size">{(selectedFile.size / (1024 * 1024)).toFixed(2)} MB</p>
              </div>
            )}
          </div>

          <button type="submit" className="btn btn-primary btn-block" disabled={loading || !selectedFile}>
            {loading ? 'Uploading...' : 'Upload Video'}
          </button>
        </form>
      </div>
    </div>
  );
}

export default UploadForm;
