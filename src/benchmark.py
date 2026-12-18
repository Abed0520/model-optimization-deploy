"""Multi-runtime benchmark with statistical reporting."""

import time
import numpy as np
import torch
from ultralytics import YOLO


def _percentile_stats(latencies: list[float]) -> dict:
    arr = np.array(latencies) * 1000
    return {
        "avg_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "fps": round(1000.0 / float(arr.mean()), 1),
    }


def benchmark_pytorch(weights: str, imgsz: int = 640, runs: int = 100, device: str = "") -> dict:
    """Benchmark PyTorch inference."""
    model = YOLO(weights)
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    for _ in range(10):
        model.predict(dummy, verbose=False, device=device)

    latencies = []
    for _ in range(runs):
        if device and "cuda" in str(device):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(dummy, verbose=False, device=device)
        if device and "cuda" in str(device):
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - t0)

    stats = _percentile_stats(latencies)
    stats["runtime"] = f"PyTorch ({'GPU' if device and 'cuda' in str(device) else 'CPU'})"
    return stats


def benchmark_onnx(onnx_path: str, imgsz: int = 640, runs: int = 100) -> dict:
    """Benchmark ONNX Runtime inference."""
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = ort.get_available_providers()
    providers = [p for p in providers if p in available]

    sess = ort.InferenceSession(onnx_path, providers=providers)
    input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape

    batch = input_shape[0] if isinstance(input_shape[0], int) else 1
    dummy = np.random.randn(batch, 3, imgsz, imgsz).astype(np.float32)

    for _ in range(10):
        sess.run(None, {input_name: dummy})

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        latencies.append(time.perf_counter() - t0)

    provider_used = "GPU" if "CUDAExecutionProvider" in providers else "CPU"
    stats = _percentile_stats(latencies)
    stats["runtime"] = f"ONNX Runtime ({provider_used})"
    stats["providers"] = providers
    return stats


def benchmark_tensorrt(onnx_path: str, imgsz: int = 640, runs: int = 100) -> dict | None:
    """Benchmark TensorRT inference (requires tensorrt + onnxruntime-gpu)."""
    try:
        import onnxruntime as ort
        if "TensorrtExecutionProvider" not in ort.get_available_providers():
            return None
    except ImportError:
        return None

    sess = ort.InferenceSession(
        onnx_path,
        providers=["TensorrtExecutionProvider", "CUDAExecutionProvider"],
    )
    input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape
    batch = input_shape[0] if isinstance(input_shape[0], int) else 1
    dummy = np.random.randn(batch, 3, imgsz, imgsz).astype(np.float32)

    for _ in range(20):
        sess.run(None, {input_name: dummy})

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        latencies.append(time.perf_counter() - t0)

    stats = _percentile_stats(latencies)
    stats["runtime"] = "TensorRT (FP16)"
    return stats


def run_all(weights: str, onnx_path: str, imgsz: int = 640, runs: int = 100, device: str = "") -> list[dict]:
    """Run all available benchmarks and return results."""
    results = []

    print(f"Benchmarking PyTorch ({runs} runs)...")
    results.append(benchmark_pytorch(weights, imgsz, runs, device))

    if onnx_path:
        print(f"Benchmarking ONNX Runtime ({runs} runs)...")
        results.append(benchmark_onnx(onnx_path, imgsz, runs))

        print(f"Checking TensorRT...")
        trt = benchmark_tensorrt(onnx_path, imgsz, runs)
        if trt:
            results.append(trt)
        else:
            print("  TensorRT not available, skipping")

    return results


def print_table(results: list[dict]):
    """Print benchmark results as a formatted table."""
    header = f"{'Runtime':<22} | {'Avg (ms)':>9} | {'P50 (ms)':>9} | {'P95 (ms)':>9} | {'P99 (ms)':>9} | {'FPS':>7}"
    sep = "-" * len(header)
    print(f"\n{header}")
    print(sep)
    for r in results:
        print(f"{r['runtime']:<22} | {r['avg_ms']:>9.1f} | {r['p50_ms']:>9.1f} | {r['p95_ms']:>9.1f} | {r['p99_ms']:>9.1f} | {r['fps']:>7.1f}")
    print()
