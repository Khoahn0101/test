# Driver Behavior Analysis Dashboard

Web application for evaluating driver behavior from in-cabin video.

## Tech Stack

- **Backend**: FastAPI (Python)
- **Frontend**: React (JavaScript)
- **Database**: SQLite

## Features

1. **Upload Video & Driver Profile**
   - Upload local videos
   - Enter driver ID and full name
   - Persist metadata to the database

2. **Verify Actions**
   - Run VideoMAE feature extraction
   - Run AMA inference to detect actions
   - Capture key frames per detected segment
   - Store detections and frames to the database

3. **Query History**
   - Search by driver ID
   - Review all detected actions
   - Preview stored frames for each action

## Setup

### System Requirements
- **Python 3.8+**
- **Node.js 16+**
- **CUDA-capable GPU** (recommended for speed)

### Quick Start (Windows helper script)

```cmd
cd src/AIcity2024-track3
start-all.bat
```

### Manual Setup

**1. Install Python dependencies**
```bash
cd src/AIcity2024-track3/web_app
pip install -r requirements.txt
```

**2. Install Node.js dependencies**
```bash
cd src/AIcity2024-track3/web_app/frontend
npm install
```

**3. Check model checkpoints**
- Feature extraction: `../feature_extraction/weights/vit_b_k710_dl_from_giant.pth` (or equivalent)
- AMA model: `../AMA/ckpt/aicity_ego_vitb_distilled/*.pth.tar`

Download them or train beforehand if the files are missing.

**4. Run the app**

Backend:
```bash
cd src/AIcity2024-track3/web_app
python app.py
```

Frontend:
```bash
cd src/AIcity2024-track3/web_app/frontend
npm start
```

## Access

- Use `http://localhost` or `http://127.0.0.1` in the browser (do not use `0.0.0.0`)
- **Frontend**: http://localhost:3000  
- **Backend API**: http://localhost:5000  
- **Swagger UI**: http://localhost:5000/docs  
- **ReDoc**: http://localhost:5000/redoc  

## Project Structure

```
web_app/
├── app.py                  # FastAPI backend application
├── inference_utils.py      # Feature extraction + AMA helpers
├── requirements.txt
├── frontend/               # React client
│   ├── package.json
│   ├── src/
│   │   ├── App.js
│   │   └── components/
│   │       ├── UploadForm.js
│   │       ├── VerifySection.js
│   │       └── QueryForm.js
│   └── public/
└── templates/              # Deprecated (legacy Flask HTML)
```

## Database Schema

- `drivers`: driver profile (id, name, timestamps)
- `videos`: uploaded videos and status
- `actions`: detected actions per video
- `frames`: stored frame snapshots for each action

## Generated Folders

- `uploads/`: raw uploaded videos
- `extracted_features_web/`: `.npz` feature files
- `saved_frames/`: images per action
- `driver_analysis.db`: SQLite database

## API Endpoints

- `POST /api/upload`: upload video + driver info
- `POST /api/verify/{video_id}`: run feature extraction + AMA
- `GET /api/query/{driver_id}`: fetch driver history
- `GET /api/frames/{action_id}`: fetch frames for an action
- `GET /frames/{filename}`: serve saved images
- `GET /docs` & `/redoc`: auto-generated API docs

## Notes

- **GPU**: strongly recommended; CPU inference is slow
- **Video length**: long clips (8–9 minutes) can take several minutes to process
- **Model loading**: first inference may take longer while checkpoints load
- **Memory**: ensure ≥8 GB RAM for long videos
- **CORS**: backend already allows `http://localhost:3000`

## Troubleshooting

1. **Missing checkpoints** → verify file paths in `feature_extraction/weights` and `AMA/ckpt`
2. **CUDA errors** → falls back to CPU if no GPU is detected
3. **Database issues** → delete `driver_analysis.db` to recreate
4. **Video unsupported** → ensure MP4/AVI/MOV/MKV
5. **CORS problems** → confirm ports 3000 (frontend) & 5000 (backend)
6. **Port conflicts** → check with `netstat -ano | findstr :3000` / `:5000`

## Development

Backend (with optional auto-reload):
```bash
cd web_app
python app.py
# or
uvicorn app:app --host 0.0.0.0 --port 5000 --reload
```

Frontend:
```bash
cd web_app/frontend
npm start
```

Build frontend:
```bash
cd web_app/frontend
npm run build
```
