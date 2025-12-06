import React, { useState } from 'react';
import { FaVideo, FaHistory } from 'react-icons/fa';
import './App.css';
import ErrorBoundary from './components/ErrorBoundary';
import UploadForm from './components/UploadForm';
import VideoDisplay from './components/VideoDisplay';
import VerifySection from './components/VerifySection';
import QueryForm from './components/QueryForm';

const NAV_ITEMS = [
  { id: 'classify', label: 'Classify Actions', icon: <FaVideo /> },
  { id: 'history', label: 'Query History', icon: <FaHistory /> },
];

function App() {
  const [currentVideoId, setCurrentVideoId] = useState(null);
  const [selectedVideoFile, setSelectedVideoFile] = useState(null);
  const [driverName, setDriverName] = useState('');
  const [activePanel, setActivePanel] = useState('classify');

  const handleVideoSelect = (file, name) => {
    setSelectedVideoFile(file);
    setDriverName(name || '');
  };

  const handleNewVideoUpload = (videoId, file = null, name = '') => {
    if (file) {
      setSelectedVideoFile(file);
      setDriverName(name);
    }
    setCurrentVideoId(videoId);
  };

  const renderClassifyView = () => (
    <>
      <header className="app-header">
        <div className="header-content">
          <p className="header-eyebrow">Monitoring Center</p>
          <h1 className="header-title">Driver Behavior Analysis</h1>
          {driverName ? (
            <p className="header-subtitle">Current driver: {driverName}</p>
          ) : (
            <p className="header-subtitle">Upload a video to start classification</p>
          )}
        </div>
      </header>

      <div className="classify-layout">
        <div className="classify-column">
          <section className="panel-stack">
            <UploadForm
              onSuccess={handleNewVideoUpload}
              onError={(error) => console.error(error)}
              onVideoSelect={handleVideoSelect}
            />
          </section>

          <section className="panel-stack">
          {currentVideoId ? (
            <VerifySection videoId={currentVideoId} />
          ) : (
            <div className="card empty-card">
              <div className="card-body">
                <p className="empty-state-title">Verify Actions</p>
                <p className="empty-state-text">
                  Upload and save a video to start running action analysis.
                </p>
              </div>
            </div>
          )}
          </section>
        </div>

        <div className="classify-video">
          {selectedVideoFile ? (
            <VideoDisplay videoFile={selectedVideoFile} driverName={driverName} />
          ) : (
            <div className="card empty-card video-placeholder">
              <div className="card-body">
                <p className="empty-state-title">Video Preview</p>
                <p className="empty-state-text">
                  The video preview will appear after you select or upload a file.
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
    </>
  );

  const renderHistoryView = () => (
    <>
      <header className="app-header">
        <div className="header-content">
          <p className="header-eyebrow">Records</p>
          <h1 className="header-title">Query Driver History</h1>
          <p className="header-subtitle">
            Search the processed and archived action history.
          </p>
        </div>
      </header>
      <div className="query-main">
        <QueryForm />
      </div>
    </>
  );

  return (
    <ErrorBoundary>
      <div className="dashboard-shell">
        <aside className="sidebar-nav">
          <div className="sidebar-logo">
            <span className="logo-mark">Đ</span>
            <div>
              <p className="logo-title">Driver Dashboard</p>
              <p className="logo-subtitle">Safety Control</p>
            </div>
          </div>

          <nav className="sidebar-menu">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${activePanel === item.id ? 'active' : ''}`}
                onClick={() => setActivePanel(item.id)}
              >
                <span className="nav-icon">{item.icon}</span>
                <span>{item.label}</span>
              </button>
            ))}
          </nav>
        </aside>

        <div className="app-wrapper">
          <div className="app">
            {activePanel === 'classify' ? renderClassifyView() : renderHistoryView()}
          </div>
        </div>
      </div>
    </ErrorBoundary>
  );
}

export default App;
