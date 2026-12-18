# Model Optimization + Deployment

Export a YOLOv8 detection model to ONNX, benchmark inference speed across runtimes (PyTorch, ONNX Runtime, TensorRT), and serve it behind a FastAPI endpoint. Includes a Dockerfile for containerized GPU deployment.

## Pipeline

```
YOLOv8 (.pt) -> ONNX Export -> Optional TensorRT -> Benchmark -> FastAPI Server -> Docker Container
```

## Features

- One-command ONNX export with dynamic batch size and input resolution options
- Side-by-side benchmarking: PyTorch vs ONNX Runtime vs TensorRT (when available)
- Latency, throughput, and memory profiling with warm-up and percentile reporting
- FastAPI inference endpoint accepting image uploads, returning detections as JSON
- Dockerfile for containerized deployment with GPU support
- Confidence and NMS threshold configuration at request time

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Export YOLOv8 to ONNX

```bash
python main.py export --weights yolov8m.pt --output models/yolov8m.onnx --imgsz 640
```

### 2. Benchmark all available runtimes

```bash
python main.py benchmark --weights yolov8m.pt --onnx models/yolov8m.onnx --imgsz 640 --runs 100
```

### 3. Start the inference API

```bash
python main.py serve --onnx models/yolov8m.onnx --port 8000
```

### 4. Test the API

```bash
# Linux / macOS / Git Bash
curl -X POST http://localhost:8000/detect -F "image=@frame.jpg" -F "conf=0.3"

# PowerShell (use curl.exe, not curl)
curl.exe -X POST http://localhost:8000/detect -F "image=@frame.jpg" -F "conf=0.3"
```

### Docker deployment

```bash
docker build -t player-detector .
docker run -p 8000:8000 player-detector
```

## Benchmark output

```
Runtime                | Avg (ms) | P50 (ms) | P95 (ms) | P99 (ms) |     FPS
PyTorch (GPU)          |     18.4 |     17.9 |     22.1 |     25.3 |    54.3
ONNX Runtime (CPU)     |     12.1 |     11.8 |     14.2 |     16.0 |    82.6
TensorRT (FP16)        |      6.3 |      6.1 |      7.4 |      8.2 |   158.7
```

## API endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/detect` | Upload an image, get back bounding boxes + confidence scores |
| GET | `/health` | Server health check with model info |
| GET | `/info` | Model metadata (input shape, classes, export settings) |

## Project structure

```
model-optimization-deploy/
  main.py              # CLI entrypoint with export/benchmark/serve commands
  Dockerfile           # Container deployment with GPU support
  requirements.txt
  models/              # Exported models stored here (not in repo)
  src/
    exporter.py        # ONNX export with shape validation and metadata
    benchmark.py       # Multi-runtime benchmark with percentile stats
    onnx_detector.py   # ONNX Runtime inference with preprocessing and NMS
    api.py             # FastAPI server for image upload detection
```

## CLI flags

### Export

| Flag | Default | Purpose |
|---|---|---|
| `--weights` | yolov8m.pt | Source PyTorch model |
| `--output` | models/yolov8m.onnx | ONNX output path |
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
