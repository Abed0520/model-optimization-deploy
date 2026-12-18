"""FastAPI inference server."""

import io
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse

from .onnx_detector import ONNXDetector

app = FastAPI(title="Player Detection API", version="1.0.0")
_detector: ONNXDetector | None = None


def create_app(onnx_path: str, imgsz: int = 640) -> FastAPI:
    global _detector
    _detector = ONNXDetector(onnx_path, imgsz=imgsz)
    return app


@app.post("/detect")
async def detect(
    image: UploadFile = File(...),
    conf: float = Form(0.35),
    iou: float = Form(0.45),
):
    """Run player detection on an uploaded image."""
    contents = await image.read()
    pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_array = np.array(pil_img)

    detections = _detector.detect(img_array, conf=conf, iou=iou)

    return {
        "detections": detections,
        "count": len(detections),
        "image_size": {"width": img_array.shape[1], "height": img_array.shape[0]},
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": _detector is not None,
    }


@app.get("/info")
def info():
    if _detector is None:
        return JSONResponse(status_code=503, content={"error": "Model not loaded"})
    return _detector.info
