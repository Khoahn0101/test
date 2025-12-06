import React from 'react';
import { FaVideo } from 'react-icons/fa';

function VideoDisplay({ videoFile, videoUrl, driverName }) {
  if (!videoFile && !videoUrl) {
    return null;
  }

  const displayUrl = videoFile ? URL.createObjectURL(videoFile) : videoUrl;

  return (
    <div className="video-display-container">
      <div className="card">
        <div className="card-header">
          <FaVideo style={{ marginRight: '0.5rem' }} />
          Video Preview {driverName && `- ${driverName}`}
        </div>
        <div className="card-body">
          <div className="video-player-wrapper">
            <video controls className="video-player" key={displayUrl}>
              <source src={displayUrl} type={videoFile?.type || 'video/mp4'} />
              Your browser does not support the video tag.
            </video>
          </div>

          {videoFile && (
            <div className="video-info">
              <div className="info-row">
                <span className="info-label">File Name:</span>
                <span className="info-value">{videoFile.name}</span>
              </div>
              <div className="info-row">
                <span className="info-label">File Size:</span>
                <span className="info-value">{(videoFile.size / (1024 * 1024)).toFixed(2)} MB</span>
              </div>
              <div className="info-row">
                <span className="info-label">File Type:</span>
                <span className="info-value">{videoFile.type || 'video/mp4'}</span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default VideoDisplay;

