
from pathlib import Path
from time import perf_counter
from threading import Lock

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "yolo11n.pt"

_model = None
_model_lock = Lock()


def load_model():
    """Load the YOLO model once."""
    global _model

    with _model_lock:
        if _model is None:
            if MODEL_PATH.exists():
                model_source = str(MODEL_PATH)
            else:
                # Ultralytics downloads the pretrained weights if needed.
                model_source = "yolo11n.pt"

            _model = YOLO(model_source)

    return _model


def predict_image(image, confidence: float = 0.25, iou: float = 0.45):
    """Run YOLO inference on an OpenCV image."""

    model = load_model()

    start_time = perf_counter()

    results = model.predict(
        source=image,
        conf=confidence,
        iou=iou,
        verbose=False,
    )

    inference_ms = (perf_counter() - start_time) * 1000

    result = results[0]
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            coordinates = box.xyxy[0].cpu().tolist()
            class_id = int(box.cls[0].item())
            score = float(box.conf[0].item())

            detections.append({
                "class_id": class_id,
                "class_name": result.names[class_id],
                "confidence": round(score, 4),
                "box": {
                    "x1": round(coordinates[0], 2),
                    "y1": round(coordinates[1], 2),
                    "x2": round(coordinates[2], 2),
                    "y2": round(coordinates[3], 2),
                },
            })

    annotated_image = result.plot()

    return {
        "detections": detections,
        "inference_ms": round(inference_ms, 2),
        "annotated_image": annotated_image,
        "image_width": int(result.orig_shape[1]),
        "image_height": int(result.orig_shape[0]),
    }
