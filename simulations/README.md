# SPIT AI Virtual Lab Experiments

An interactive collection of AI and machine learning experiments developed for the SPIT Virtual Lab.

## Experiments

### AI-1: Search Algorithms
- Visualizes search algorithms and their execution.
- Demonstrates pathfinding and heuristic comparisons.

### AI-5: Q-Learning Gridworld
- Demonstrates reinforcement learning using Q-learning.
- Visualizes agent training and policy learning in a grid environment.

### AI-6: Optical Character Recognition (OCR)
- Performs OCR on uploaded images using Tesseract.
- Includes image preprocessing and OCR visualization.
- Uses a FastAPI backend.

### AI-8: YOLO Object Detection
- Demonstrates object detection concepts, including IoU and Non-Maximum Suppression.
- Supports inference on uploaded images using YOLO11n.
- Uses a FastAPI backend and a locally stored model.

## Tech Stack

**Frontend**
- React
- TypeScript
- Vite
- CSS

**Backend**
- Python
- FastAPI
- Tesseract OCR
- Ultralytics YOLO
- OpenCV
- NumPy

## Project Structure

```text
simulations/
├── ai6-backend/
│   ├── main.py
│   └── requirements.txt
├── ai8-backend/
│   ├── app/
│   │   ├── main.py
│   │   └── detector.py
│   ├── models/
│   │   └── yolo11n.pt
│   └── requirements.txt
├── public/
├── src/
│   ├── core/
│   └── experiments/
├── package.json
└── README.md
```

## Setup

### 1. Frontend

Run from the `simulations` directory:

```bash
npm install
npm run dev
```

Open the local URL displayed by Vite.

### 2. AI-6 OCR Backend

Tesseract OCR must be installed separately on your system.

Install the Python dependencies:

```bash
cd ai6-backend
pip install -r requirements.txt
```

Start the backend:

```bash
python -m uvicorn main:app --reload --port 8001
```

Endpoints:
- Health check: `http://127.0.0.1:8001/health`
- OCR API: `http://127.0.0.1:8001/api/ocr`

### 3. AI-8 YOLO Backend

Install the Python dependencies:

```bash
cd ai8-backend
pip install -r requirements.txt
```

Start the backend:

```bash
python -m uvicorn app.main:app --reload --port 8000
```

Endpoints:
- Health check: `http://127.0.0.1:8000/health`
- API documentation: `http://127.0.0.1:8000/docs`
- Prediction API: `http://127.0.0.1:8000/predict`

The YOLO11n model weights are stored in `ai8-backend/models/yolo11n.pt`.

## Notes

- AI-1 and AI-5 run directly in the frontend.
- AI-6 requires its Python backend and a local Tesseract installation.
- AI-8 requires its Python backend.
- Start the relevant backend before using AI-6 or AI-8.
