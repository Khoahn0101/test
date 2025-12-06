"""
FastAPI Web Application for Driver Behavior Analysis Dashboard
"""
import os
import sys
import json
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple
import sqlite3
import uvicorn

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, status
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../AMA'))

# Import inference utils (feature extraction + AMA pipeline)
import importlib.util
inference_utils_path = os.path.join(os.path.dirname(__file__), 'inference_utils.py')
spec = importlib.util.spec_from_file_location("inference_utils", inference_utils_path)
inference_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference_utils)
run_full_pipeline = inference_utils.run_full_pipeline

# Initialize FastAPI app
app = FastAPI(
    title="Driver Behavior Analysis Dashboard",
    description="Web application for evaluating driver behavior from in-cabin video",
    version="1.0.0"
)

# CORS middleware - Allow React frontend to access API
# Allow all origins for development (can be restricted in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
UPLOAD_FOLDER = 'uploads'               # raw uploaded videos
FEATURES_FOLDER = 'extracted_features_web'  # features extracted for web videos
FRAMES_FOLDER = 'saved_frames'
DATABASE = 'driver_analysis.db'
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB
ALLOWED_FEATURE_EXTENSIONS = {'npz'}

# Create necessary directories
for folder in [UPLOAD_FOLDER, FEATURES_FOLDER, FRAMES_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# Mount static files for frames
app.mount("/frames", StaticFiles(directory=FRAMES_FOLDER), name="frames")

# Action class names (16 classes for AICity)
# Simplified labels without Left/Right distinctions
ACTION_CLASSES = [
    "Normal Forward Driving",   # 0
    "Drinking",                 # 1
    "Phone Call",               # 2 (was Phone Call Right)
    "Phone Call",               # 3 (was Phone Call Left)
    "Eating",                   # 4
    "Texting",                  # 5 (was Text Right)
    "Texting",                  # 6 (was Text Left)
    "Reaching Behind",          # 7
    "Adjust Control Panel",     # 8
    "Pick Up From Floor",       # 9 (was Driver)
    "Pick Up From Floor",       # 10 (was Passenger)
    "Talk to Passenger",        # 11 (was at the right)
    "Talk to Passenger",        # 12 (was at backseat)
    "Yawning",                  # 13
    "Hand on Head",             # 14
    "Singing or Dancing"        # 15
]

# Pydantic models for request/response
class UploadResponse(BaseModel):
    success: bool
    video_id: Optional[int] = None
    message: str

class VerifyResponse(BaseModel):
    success: bool
    video_id: int
    num_actions: int
    actions: List[dict]
    message: str

class DriverInfo(BaseModel):
    driver_id: str
    driver_name: str
    created_at: str

class ActionInfo(BaseModel):
    action_id: int
    action_class: str
    action_class_id: int
    start_time: float
    end_time: float
    confidence: float
    verified_at: str
    video_id: int
    video_filename: str
    frames: List[dict]

class QueryResponse(BaseModel):
    success: bool
    driver: DriverInfo
    actions: List[ActionInfo]
    total_actions: int

# Database initialization
def init_db():
    """Initialize SQLite database with required tables"""
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()
    
    # Drivers table
    c.execute('''
        CREATE TABLE IF NOT EXISTS drivers (
            driver_id TEXT PRIMARY KEY,
            driver_name TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Videos table
    c.execute('''
        CREATE TABLE IF NOT EXISTS videos (
            video_id INTEGER PRIMARY KEY AUTOINCREMENT,
            driver_id TEXT NOT NULL,
            video_filename TEXT NOT NULL,
            video_path TEXT,
            feature_path TEXT,
            fps REAL DEFAULT 30.0,
            duration REAL,
            uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'uploaded',
            FOREIGN KEY (driver_id) REFERENCES drivers(driver_id)
        )
    ''')
    _ensure_video_columns(conn)
    
    # Actions table (detected actions)
    c.execute('''
        CREATE TABLE IF NOT EXISTS actions (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER NOT NULL,
            driver_id TEXT NOT NULL,
            action_class TEXT NOT NULL,
            action_class_id INTEGER NOT NULL,
            start_time REAL NOT NULL,
            end_time REAL NOT NULL,
            confidence REAL NOT NULL,
            verified_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (video_id) REFERENCES videos(video_id),
            FOREIGN KEY (driver_id) REFERENCES drivers(driver_id)
        )
    ''')
    
    # Frames table (saved frames from action segments)
    c.execute('''
        CREATE TABLE IF NOT EXISTS frames (
            frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
            action_id INTEGER NOT NULL,
            frame_path TEXT NOT NULL,
            frame_timestamp REAL NOT NULL,
            FOREIGN KEY (action_id) REFERENCES actions(action_id)
        )
    ''')
    
    conn.commit()
    conn.close()


def _ensure_video_columns(conn: sqlite3.Connection):
    """
    Handle legacy databases that were created before feature_path/fps/duration
    columns existed. Adds the columns if they are missing.
    """
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(videos)")
    existing_columns = {row[1] for row in cursor.fetchall()}

    statements = []
    if 'feature_path' not in existing_columns:
        statements.append("ALTER TABLE videos ADD COLUMN feature_path TEXT")
    if 'fps' not in existing_columns:
        statements.append("ALTER TABLE videos ADD COLUMN fps REAL DEFAULT 30.0")
    if 'duration' not in existing_columns:
        statements.append("ALTER TABLE videos ADD COLUMN duration REAL")

    for stmt in statements:
        cursor.execute(stmt)

    if statements:
        conn.commit()

def extract_frames_for_action(
    video_path: str,
    video_id: int,
    action_id: int,
    action_class: str,
    start_time: float,
    end_time: float,
    confidence: float,
    saved_frames_dir: str,
    num_frames: int = 3
) -> List[Tuple[str, float]]:
    """
    Extract representative frames from video for a detected action segment.
    
    Args:
        video_path: Path to video file
        video_id: Video ID for unique naming
        action_id: Action ID for naming
        action_class: Action class name for readable filename
        start_time: Start time of action (seconds)
        end_time: End time of action (seconds)
        confidence: Confidence score
        saved_frames_dir: Directory to save frames (organized by driver_id)
        num_frames: Number of frames to extract (default: 3)
    
    Returns:
        List of (frame_path, timestamp) tuples
    """
    if not os.path.exists(video_path):
        return []
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_paths = []
    
    # Calculate frame numbers for start, middle, and end of action
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)
    duration = end_time - start_time
    
    if duration <= 0 or start_frame >= end_frame:
        cap.release()
        return []
    
    # Extract frames at evenly spaced intervals
    frame_indices = []
    if num_frames == 1:
        # Extract middle frame
        mid_frame = (start_frame + end_frame) // 2
        frame_indices = [mid_frame]
    else:
        # Extract frames at start, middle, end, and evenly spaced in between
        step = max(1, (end_frame - start_frame) // (num_frames - 1))
        for i in range(num_frames):
            frame_idx = start_frame + i * step
            if frame_idx > end_frame:
                frame_idx = end_frame
            frame_indices.append(frame_idx)
    
    # Remove duplicates and sort
    frame_indices = sorted(list(set(frame_indices)))
    
    # Sanitize action_class for filename (remove spaces and special chars)
    safe_action_class = action_class.replace(" ", "_").replace("/", "-")
    
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        if ret:
            timestamp = frame_idx / fps
            # Save frame with unique naming: vid{video_id}_act{action_id}_{action_class}_t{time}_conf{conf}.jpg
            # This ensures uniqueness across multiple videos and actions from the same driver
            frame_filename = f"vid{video_id}_act{action_id}_{safe_action_class}_t{timestamp:.2f}s_conf{confidence:.3f}.jpg"
            frame_path = os.path.join(saved_frames_dir, frame_filename)
            
            # Save frame as JPEG
            cv2.imwrite(frame_path, frame)
            frame_paths.append((frame_path, timestamp))
    
    cap.release()
    return frame_paths

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_FEATURE_EXTENSIONS

@app.on_event("startup")
async def startup_event():
    init_db()
    print("Database initialized")


@app.post("/api/upload", response_model=UploadResponse)
async def upload_video(
    video: UploadFile = File(...),
    driver_id: str = Form(...),
    driver_name: str = Form(...),
) -> UploadResponse:
    """Upload raw video and register driver information"""
    try:
        if not driver_id.strip() or not driver_name.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Driver ID and name are required"
            )

        # Save video file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        safe_filename = f"{timestamp}_{video.filename}"
        video_path = os.path.join(UPLOAD_FOLDER, safe_filename)

        content = await video.read()
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File too large. Maximum size: {MAX_FILE_SIZE / (1024*1024):.0f}MB"
            )

        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        with open(video_path, 'wb') as f:
            f.write(content)

        # Save/update driver info and video record
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()

        c.execute('''
            INSERT OR REPLACE INTO drivers (driver_id, driver_name, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
        ''', (driver_id.strip(), driver_name.strip()))

        c.execute('''
            INSERT INTO videos (driver_id, video_filename, video_path, status)
            VALUES (?, ?, ?, ?)
        ''', (driver_id.strip(), safe_filename, video_path, 'uploaded'))

        video_id = c.lastrowid
        conn.commit()
        conn.close()
        
        return UploadResponse(
            success=True,
            video_id=video_id,
            message="Video uploaded successfully"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.post("/api/verify/{video_id}", response_model=VerifyResponse)
async def verify_actions(
    video_id: int,
    feature_model: str = Form('vitb'),
    ama_model: str = Form('vitb_identity'),
):
    """
    Run AMA inference on features (skip feature extraction if features already exist)
    
    Args:
        video_id: Video ID to process
        feature_model: Backbone for feature extraction ('vitb', 'vith', 'vitg')
        ama_model: AMA neck model ('vitb_identity', 'vitb_sppf', 'vith_identity',
                   'vith_sppf', 'vitg_identity', 'vitg_sppf')
    """
    try:
        # Validate models
        valid_features = ['vitb', 'vith', 'vitg']
        valid_ama = [
            'vitb_identity', 'vitb_sppf',
            'vith_identity', 'vith_sppf',
            'vitg_identity', 'vitg_sppf',
        ]
        if feature_model not in valid_features:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid feature_model: {feature_model}. Must be one of {valid_features}"
            )
        if ama_model not in valid_ama:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid ama_model: {ama_model}. Must be one of {valid_ama}"
            )
        if not ama_model.startswith(feature_model):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Incompatible feature_model '{feature_model}' and ama_model '{ama_model}'. "
                       f"Backbone must match (e.g. vitb + vitb_identity/vitb_sppf)."
            )

        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()

        # Get video info
        c.execute('SELECT video_path, driver_id FROM videos WHERE video_id = ?', (video_id,))
        result = c.fetchone()

        if not result:
            conn.close()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Video not found"
            )

        video_path, driver_id = result

        if not video_path or not os.path.exists(video_path):
            conn.close()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Video file not found: {video_path}"
            )

        # Update status
        c.execute('UPDATE videos SET status = ? WHERE video_id = ?', ('processing', video_id))
        conn.commit()
        conn.close()

        # Run full pipeline: video -> features -> AMA
        # Note: This does NOT require a JSON file - features are loaded directly by path
        print(f"Running full pipeline with feature_model={feature_model}, ama_model={ama_model} on video: {video_path}")
        actions, feature_path, fps, duration = run_full_pipeline(
            video_path=video_path,
            feature_model=feature_model,
            ama_model=ama_model,
            feature_output_dir=FEATURES_FOLDER,
        )

        # Step 3: Save results to database and extract frames
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        
        # Organize frames by driver_id for easy querying
        # Structure: saved_frames/{driver_id}/vid{video_id}_act{action_id}_...jpg
        saved_frames_dir = os.path.join(FRAMES_FOLDER, driver_id)
        os.makedirs(saved_frames_dir, exist_ok=True)
        
        # Extract frames for detected actions (filtered to confidence > 50% in inference_utils)
        action_ids = []
        for seg_idx, seg in enumerate(actions):
            action_class_id = int(seg['label'])
            action_class = ACTION_CLASSES[action_class_id] if action_class_id < len(ACTION_CLASSES) else f"Class_{action_class_id}"
            
            # Insert action
            c.execute('''
                INSERT INTO actions (video_id, driver_id, action_class, action_class_id, 
                                   start_time, end_time, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (video_id, driver_id, action_class, action_class_id,
                  float(seg['t-start']), float(seg['t-end']), float(seg['score'])))
            
            action_id = c.lastrowid
            action_ids.append(action_id)
            
            # Extract frames for this action segment
            # Include video_id and action_class in filename for uniqueness
            frame_paths = extract_frames_for_action(
                video_path=video_path,
                video_id=video_id,
                action_id=action_id,
                action_class=action_class,
                start_time=float(seg['t-start']),
                end_time=float(seg['t-end']),
                confidence=float(seg['score']),
                saved_frames_dir=saved_frames_dir,
                num_frames=3  # Extract 3 representative frames per action
            )
            
            # Save frame records
            for frame_path, frame_time in frame_paths:
                c.execute('''
                    INSERT INTO frames (action_id, frame_path, frame_timestamp)
                    VALUES (?, ?, ?)
                ''', (action_id, frame_path, frame_time))
        
        # Update video status and save feature_path, fps, duration
        c.execute('''
            UPDATE videos 
            SET status = ?, feature_path = ?, fps = ?, duration = ?
            WHERE video_id = ?
        ''', ('completed', feature_path, fps, duration, video_id))
        conn.commit()
        conn.close()
        
        # Add action_class name to each action for frontend display
        actions_with_names = []
        for seg in actions:
            action_class_id = int(seg['label'])
            action_class = ACTION_CLASSES[action_class_id] if action_class_id < len(ACTION_CLASSES) else f"Class_{action_class_id}"
            actions_with_names.append({
                **seg,
                'action_class': action_class,
                'action_class_id': action_class_id
            })
        
        return VerifyResponse(
            success=True,
            video_id=video_id,
            num_actions=len(actions_with_names),
            actions=actions_with_names,
            message="Verification completed successfully"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        # Update status to failed
        try:
            conn = sqlite3.connect(DATABASE)
            c = conn.cursor()
            c.execute('UPDATE videos SET status = ? WHERE video_id = ?', ('failed', video_id))
            conn.commit()
            conn.close()
        except:
            pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/api/query/{driver_id}", response_model=QueryResponse)
async def query_driver(driver_id: str):
    """Query driver history by driver ID"""
    try:
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        
        # Get driver info
        c.execute('SELECT driver_id, driver_name, created_at FROM drivers WHERE driver_id = ?', (driver_id,))
        driver_info = c.fetchone()
        
        if not driver_info:
            conn.close()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Driver not found"
            )
        
        # Get all actions for this driver
        c.execute('''
            SELECT a.action_id, a.action_class, a.action_class_id, a.start_time, 
                   a.end_time, a.confidence, a.verified_at, v.video_id, v.video_filename
            FROM actions a
            JOIN videos v ON a.video_id = v.video_id
            WHERE a.driver_id = ?
            ORDER BY a.verified_at DESC
        ''', (driver_id,))
        
        actions = []
        for row in c.fetchall():
            action_id, action_class, class_id, start_time, end_time, confidence, verified_at, vid_id, vid_filename = row
            
            # Get frames for this action
            c.execute('''
                SELECT frame_path, frame_timestamp
                FROM frames
                WHERE action_id = ?
                ORDER BY frame_timestamp
            ''', (action_id,))
            
            frames = [{'path': f[0], 'timestamp': f[1]} for f in c.fetchall()]
            
            actions.append(ActionInfo(
                action_id=action_id,
                action_class=action_class,
                action_class_id=class_id,
                start_time=start_time,
                end_time=end_time,
                confidence=confidence,
                verified_at=verified_at,
                video_id=vid_id,
                video_filename=vid_filename,
                frames=frames
            ))
        
        conn.close()
        
        return QueryResponse(
            success=True,
            driver=DriverInfo(
                driver_id=driver_info[0],
                driver_name=driver_info[1],
                created_at=driver_info[2]
            ),
            actions=actions,
            total_actions=len(actions)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/api/frames/{action_id}")
async def get_action_frames(action_id: int):
    """Get all frames for a specific action"""
    try:
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        
        c.execute('''
            SELECT frame_path, frame_timestamp
            FROM frames
            WHERE action_id = ?
            ORDER BY frame_timestamp
        ''', (action_id,))
        
        frames = [{'path': f[0], 'timestamp': f[1]} for f in c.fetchall()]
        
        conn.close()
        
        return {
            'success': True,
            'action_id': action_id,
            'frames': frames
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/docs")
async def docs():
    """API documentation (FastAPI auto-generated)"""
    return {"message": "Visit /docs for Swagger UI or /redoc for ReDoc"}

if __name__ == '__main__':
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8081,
        reload=True
    )

