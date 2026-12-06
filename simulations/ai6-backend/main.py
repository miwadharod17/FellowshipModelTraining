from io import BytesIO
from pathlib import Path

import pytesseract
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pytesseract import Output

TESSERACT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

if TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)

app = FastAPI(title="SPIT Virtual Lab - AI-6 OCR API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "running", "service": "AI-6 OCR Backend"}


@app.get("/health")
def health():
    try:
        version = str(pytesseract.get_tesseract_version())
        languages = pytesseract.get_languages(config="")
        return {
            "status": "healthy",
            "tesseract_version": version,
            "available_languages": languages,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/ocr")
async def recognize_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")

        image = Image.open(BytesIO(contents)).convert("RGB")

        data = pytesseract.image_to_data(
            image,
            lang="eng",
            config="--oem 3 --psm 6",
            output_type=Output.DICT,
        )

        words = []
        lines = {}

        for i, raw_text in enumerate(data["text"]):
            text = raw_text.strip()
            try:
                confidence = float(data["conf"][i])
            except (ValueError, TypeError):
                confidence = -1

            if not text or confidence < 0:
                continue

            word = {
                "text": text,
                "confidence": round(confidence / 100, 4),
                "x": int(data["left"][i]),
                "y": int(data["top"][i]),
                "width": int(data["width"][i]),
                "height": int(data["height"][i]),
                "block_num": int(data["block_num"][i]),
                "par_num": int(data["par_num"][i]),
                "line_num": int(data["line_num"][i]),
            }
            words.append(word)

            line_key = (
                word["block_num"],
                word["par_num"],
                word["line_num"],
            )
            lines.setdefault(line_key, []).append(text)

        recognized_text = "\n".join(
            " ".join(line_words) for line_words in lines.values()
        )

        confidences = [word["confidence"] for word in words]
        mean_confidence = (
            round(sum(confidences) / len(confidences), 4)
            if confidences else 0
        )

        return {
            "recognized_text": recognized_text,
            "words": words,
            "word_count": len(words),
            "mean_confidence": mean_confidence,
            "image_width": image.width,
            "image_height": image.height,
            "engine": "Tesseract OCR 5",
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OCR failed: {exc}")
