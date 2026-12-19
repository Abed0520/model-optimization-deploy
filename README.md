# Model Optimization + Deployment

Export a YOLOv8 detection model to ONNX, benchmark inference speed across runtimes, and serve it behind a FastAPI endpoint. Includes a Dockerfile for containerized GPU deployment.

## Why

A trained PyTorch model is not production-ready. It needs to be exported to an optimized runtime, benchmarked to know what hardware it needs, and wrapped in an API so other services can call it. This project handles the full path from `.pt` file to a deployed inference endpoint, with hard numbers at each step.

## Features

- **ONNX export**: one-command conversion with dynamic batch size, configurable input resolution, and opset version
- **Multi-runtime benchmark**: side-by-side comparison of PyTorch, ONNX Runtime, and TensorRT (when available) with latency percentiles (P50, P95, P99), throughput, and memory profiling
- **Inference API**: FastAPI endpoint that accepts image uploads and returns bounding boxes with confidence scores as JSON
- **Request-time config**: confidence and NMS thresholds can be set per request
- **Docker deployment**: Dockerfile for containerized GPU inference
- **Health and metadata**: `/health` and `/info` endpoints for monitoring and model introspection

## How it works

1. **Export.** The YOLOv8 `.pt` model is loaded via ultralytics, exported to ONNX with shape validation and metadata. Dynamic batch axes are enabled by default for flexible batching at inference time.

2. **Benchmark.** A synthetic input tensor is generated at the target resolution. Each runtime (PyTorch, ONNX Runtime, TensorRT) runs a warm-up phase, then N timed iterations. The benchmark reports average latency, percentiles (P50/P95/P99), FPS, and peak memory.

3. **Serve.** The ONNX model is loaded into ONNX Runtime. FastAPI exposes a `/detect` endpoint that accepts an image upload, preprocesses it (resize, normalize, CHW transpose), runs inference, applies NMS, and returns detections as JSON.

4. **Deploy.** The Dockerfile packages the model, dependencies, and server into a container. Inside the container the API binds to `0.0.0.0` for host accessibility; local development uses `127.0.0.1`.

## Results

Sample benchmark output (YOLOv8m, 640x640, 100 runs):

```
Runtime                | Avg (ms) | P50 (ms) | P95 (ms) | P99 (ms) |     FPS
PyTorch (GPU)          |     18.4 |     17.9 |     22.1 |     25.3 |    54.3
ONNX Runtime (CPU)     |     12.1 |     11.8 |     14.2 |     16.0 |    82.6
TensorRT (FP16)        |      6.3 |      6.1 |      7.4 |      8.2 |   158.7
```

## Tech stack

| Layer | Tools |
|---|---|
| Model export | Ultralytics, ONNX |
| Inference | ONNX Runtime, TensorRT (optional) |
| API | FastAPI, Uvicorn |
| Containerization | Docker |
| Preprocessing | OpenCV, NumPy |

## How to run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Export YOLOv8 to ONNX:
```bash
python main.py export --weights yolov8m.pt --output models/yolov8m.onnx --imgsz 640
```

3. Benchmark all available runtimes:
```bash
python main.py benchmark --weights yolov8m.pt --onnx models/yolov8m.onnx --runs 100
```

4. Start the inference API:
```bash
python main.py serve --onnx models/yolov8m.onnx --port 8000
```

5. Test the endpoint:
```bash
# Linux / macOS / Git Bash
curl -X POST http://localhost:8000/detect -F "image=@frame.jpg" -F "conf=0.3"

# PowerShell (use curl.exe, not curl)
curl.exe -X POST http://localhost:8000/detect -F "image=@frame.jpg" -F "conf=0.3"
```

6. Docker deployment:
```bash
docker build -t player-detector .
docker run -p 8000:8000 player-detector
```

## API endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/detect` | Upload an image, get bounding boxes + confidence scores |
| GET | `/health` | Server health check with model info |
| GET | `/info` | Model metadata (input shape, classes, export settings) |

## CLI flags

### Export

| Flag | Default | Purpose |
|---|---|---|
| `--weights` | `yolov8m.pt` | Source PyTorch model |
| `--output` | `models/yolov8m.onnx` | ONNX output path |
| `--imgsz` | 640 | Input resolution |
| `--opset` | 17 | ONNX opset version |
| `--half` | off | FP16 export |
| `--static` | off | Disable dynamic batch axes |

### Benchmark

| Flag | Default | Purpose |
|---|---|---|
| `--runs` | 100 | Number of inference iterations |
| `--device` | auto | Force cpu/cuda device |
| `--output` | none | Save results as JSON |

### Serve

| Flag | Default | Purpose |
|---|---|---|
| `--onnx` | required | Path to ONNX model |
| `--port` | 8000 | Server port |
| `--imgsz` | 640 | Input resolution |

## Project structure

```
model-optimization-deploy/
  main.py              # CLI with export/benchmark/serve commands
  Dockerfile           # Container deployment with GPU support
  requirements.txt
  models/              # Exported models (not in repo)
  src/
    exporter.py        # ONNX export with shape validation and metadata
    benchmark.py       # Multi-runtime benchmark with percentile stats
    onnx_detector.py   # ONNX Runtime inference with preprocessing and NMS
    api.py             # FastAPI server for image upload detection
```
