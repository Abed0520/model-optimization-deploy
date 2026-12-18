"""ONNX export with validation."""

import json
from pathlib import Path

import numpy as np
import onnx
from ultralytics import YOLO


def export_to_onnx(
    weights: str,
    output: str,
    imgsz: int = 640,
    opset: int = 17,
    simplify: bool = True,
    dynamic: bool = True,
    half: bool = False,
) -> dict:
    """Export YOLOv8 weights to ONNX format.

    Returns:
        Export metadata dict.
    """
    model = YOLO(weights)

    result = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic,
        half=half,
    )

    onnx_path = result if isinstance(result, str) else str(Path(weights).with_suffix(".onnx"))

    if output != onnx_path:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(onnx_path).rename(output)

    onnx_model = onnx.load(output)
    onnx.checker.check_model(onnx_model)

    input_info = onnx_model.graph.input[0]
    input_shape = [d.dim_value for d in input_info.type.tensor_type.shape.dim]

    file_size_mb = Path(output).stat().st_size / (1024 * 1024)

    meta = {
        "source_weights": weights,
        "output": output,
        "imgsz": imgsz,
        "opset": opset,
        "dynamic_axes": dynamic,
        "half_precision": half,
        "input_shape": input_shape,
        "file_size_mb": round(file_size_mb, 2),
        "valid": True,
    }

    meta_path = Path(output).with_suffix(".json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Exported to {output} ({file_size_mb:.1f} MB)")
    print(f"Input shape: {input_shape}")
    print(f"Metadata: {meta_path}")

    return meta
