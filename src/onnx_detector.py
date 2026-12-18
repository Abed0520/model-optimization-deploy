"""ONNX Runtime inference wrapper with preprocessing and NMS."""

import numpy as np
import onnxruntime as ort
import cv2


class ONNXDetector:
    """Run YOLOv8 ONNX model inference with pre/post processing."""

    def __init__(self, model_path: str, imgsz: int = 640):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available = ort.get_available_providers()
        self.providers = [p for p in providers if p in available]

        self.session = ort.InferenceSession(model_path, providers=self.providers)
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = imgsz

        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = eval(meta.get("names", "{}")) if "names" in meta else {0: "person"}

    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
        """Resize and normalize image for inference.

        Returns:
            (input_tensor, scale_factors, padding)
        """
        h, w = image.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(image, (nw, nh))

        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        pad_x = (self.imgsz - nw) // 2
        pad_y = (self.imgsz - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        blob = canvas.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]

        return blob, (scale, scale), (pad_x, pad_y)

    def postprocess(
        self,
        output: np.ndarray,
        scale: tuple[float, float],
        padding: tuple[int, int],
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
    ) -> list[dict]:
        """Apply NMS and map boxes back to original image coordinates."""
        predictions = output[0].T

        scores = predictions[:, 4:].max(axis=1)
        mask = scores >= conf_thresh
        predictions = predictions[mask]
        scores = scores[mask]

        if len(predictions) == 0:
            return []

        class_ids = predictions[:, 4:].argmax(axis=1)

        cx, cy, w, h = predictions[:, 0], predictions[:, 1], predictions[:, 2], predictions[:, 3]
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        pad_x, pad_y = padding
        sx, sy = scale
        x1 = (x1 - pad_x) / sx
        y1 = (y1 - pad_y) / sy
        x2 = (x2 - pad_x) / sx
        y2 = (y2 - pad_y) / sy

        boxes_cv = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_cv, scores.tolist(), conf_thresh, iou_thresh)
        indices = np.array(indices).flatten()

        results = []
        for i in indices:
            results.append({
                "bbox": [round(float(x1[i])), round(float(y1[i])), round(float(x2[i])), round(float(y2[i]))],
                "confidence": round(float(scores[i]), 3),
                "class_id": int(class_ids[i]),
                "class_name": self.names.get(int(class_ids[i]), "unknown"),
            })

        return results

    def detect(self, image: np.ndarray, conf: float = 0.35, iou: float = 0.45) -> list[dict]:
        """Full detection pipeline: preprocess → infer → postprocess."""
        blob, scale, padding = self.preprocess(image)
        output = self.session.run(None, {self.input_name: blob})[0]
        return self.postprocess(output, scale, padding, conf, iou)

    @property
    def info(self) -> dict:
        return {
            "input_name": self.input_name,
            "imgsz": self.imgsz,
            "providers": self.providers,
            "classes": self.names,
        }
