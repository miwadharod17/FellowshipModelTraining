
import base64

import cv2
import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.detector import predict_image, load_model, MODEL_PATH


app = FastAPI(
    title="AI-8 YOLO Object Detection API",
    description="Real-time image-based object detection using YOLO",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_FILE_SIZE = 10 * 1024 * 1024


@app.get("/")
def root():
    return {
        "message": "AI-8 YOLO Object Detection API",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": MODEL_PATH.exists(),
        "model": "yolo11n.pt",
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    confidence: float = Form(0.25),
    iou: float = Form(0.45),
):
    if not 0.0 <= confidence <= 1.0:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0 and 1",
        )

    if not 0.0 <= iou <= 1.0:
        raise HTTPException(
            status_code=400,
            detail="IoU must be between 0 and 1",
        )

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG, or WebP image",
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty",
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB",
        )

    image_array = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode the uploaded image",
        )

    try:
        result = predict_image(
            image=image,
            confidence=confidence,
            iou=iou,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(exc)}",
        )

    encoded_image = cv2.imencode(
        ".jpg",
        result["annotated_image"],
    )[1].tobytes()

    image_base64 = base64.b64encode(
        encoded_image
    ).decode("utf-8")

    return {
        "filename": file.filename,
        "detections": result["detections"],
        "detection_count": len(result["detections"]),
        "inference_ms": result["inference_ms"],
        "image_width": result["image_width"],
        "image_height": result["image_height"],
        "annotated_image": f"data:image/jpeg;base64,{image_base64}",
        "confidence_threshold": confidence,
        "iou_threshold": iou,
    }
