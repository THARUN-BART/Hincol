# HINCOL AI – Smart PPE Monitoring System

A full-stack FastAPI + OpenCV + Ultralytics YOLOv8 web application for monitoring plant CCTV streams, testing recorded footage, logging PPE safety violations with evidence snapshots, and managing safety incident workflows.

## 1. Key Features
- **Multi-View Safety Dashboard** (`Overview`, `Live Cameras`, `Violations & Evidence`, `AI Inspection Lab`, `Model & Settings`) with zero external CDN dependencies (runs completely offline on private plant networks).
- **Live Camera Management**: Add, edit, enable/disable, and delete cameras via the UI (`cameras.json` persistence, automatic RTSP credential masking in API responses, per-zone `required_ppe` rules).
- **Flexible Video Sources**:
  - `demo://gate`, `demo://yard`, `demo://production` — built-in synthetic plant CCTV feeds for immediate local testing.
  - Local video files (e.g., `data/samples/sample_gate_feed.mp4`) — automatically loop on EOF.
  - Local USB webcam (`"0"`) and RTSP/HTTP CCTV streams with automatic reconnect backoff.
- **Dual Inference Engine**:
  - **YOLOv8 Mode (`YOLO_MODEL`)**: Automatically activates when `models/ppe_best.pt` is present.
  - **Demo Simulation Mode (`DEMO_SIMULATION`)**: Explicit fallback for local testing when no trained weights exist yet; clearly tagged in the UI and database so simulated events are never mistaken for real model output.
- **Incident Review Workflow & Evidence Gallery**: Inspect captured JPEG evidence snapshots, filter events by camera/PPE type/status/search, mark events `OPEN` → `ACKNOWLEDGED` → `RESOLVED` with reviewer notes, and export filtered CSV reports.
- **AI Inspection Lab**: Upload `.jpg`/`.png` images or `.mp4`/`.avi` video clips (or test bundled files from `data/samples/` in one click) for on-demand PPE inspection.
- **YOLOv8 Training Pipeline**: Ready-to-use training & validation script (`scripts/train_ppe_model.py`) and dataset config template (`models/ppe_dataset.example.yaml`).

## 2. Project Structure
```text
hincol_ai_ppe/
├── backend/
│   ├── main.py              # FastAPI app, REST API & MJPEG streaming
│   ├── camera_manager.py    # Thread-safe camera config & worker manager
│   ├── detector.py          # YOLOv8 PPE detector + demo fallback
│   ├── demo.py              # Synthetic industrial scenes & OpenCV preview
│   └── database.py          # SQLite persistence, migrations & analytics
├── frontend/                # React + Vite frontend (managed with Bun)
│   ├── src/App.jsx          # Multi-view safety operations dashboard
│   ├── src/index.css        # Dashboard styles
│   └── dist/                # Production build served by FastAPI
├── scripts/
│   ├── generate_demo_media.py  # Generates data/samples/*.jpg and *.mp4
│   └── train_ppe_model.py      # Trains & exports YOLOv8 weights
├── model/
│   ├── ppe_best.pt          # Trained YOLOv8s weights
│   ├── test_model.py        # Single-image CLI test script
│   ├── live_camera_ai.py    # Standalone OpenCV live viewer
│   ├── finetune_ppe_colab.ipynb
│   └── ppe_dataset.example.yaml
├── tests/
│   └── test_app.py          # Unit + handler integration tests
├── .vscode/                 # Launch & task configs for VS Code
├── cameras.json             # Active camera inventory (gitignored)
├── cameras.example.json     # Synthetic demo camera template
├── requirements.txt
├── docker-compose.yml
└── Dockerfile
```

## 3. Quick Start (Windows PowerShell / VS Code)

### Option A: Using the existing `.venv`
```powershell
.venv\Scripts\Activate.ps1
python scripts/generate_demo_media.py
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Option B: Fresh Setup
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python scripts/generate_demo_media.py
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **`http://127.0.0.1:8000`** in your browser.
In VS Code, you can also press **F5** using `.vscode/launch.json` (`HINCOL AI: Run FastAPI Server`).

## 4. Running Automated Tests
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 5. Switching to Real Cameras & Custom YOLOv8 Model
1. **Add RTSP Cameras**: Click **+ Add Camera** in the **Live Cameras** tab (or edit `cameras.json`).
2. **Train or Place Your Model**:
   - Place trained weights at `model/ppe_best.pt`, or train on your labeled dataset:
     ```powershell
     .venv\Scripts\python.exe scripts/train_ppe_model.py --data model/ppe_dataset.yaml --epochs 50
     ```
   - Click **Reload** (or restart the server).
3. **Production Scaling Notes**:
   - For 50+ cameras, deploy behind HTTPS with authentication, move SQLite to PostgreSQL, and run dedicated GPU inference workers rather than one capture/inference thread per camera on a single laptop.
