"""Model Optimization + Deployment — CLI entrypoint."""

import argparse
import json
from pathlib import Path

from src.exporter import export_to_onnx
from src.benchmark import run_all, print_table


def cmd_export(args):
    """Export YOLOv8 to ONNX."""
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    meta = export_to_onnx(
        weights=args.weights,
        output=args.output,
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=not args.no_simplify,
        dynamic=not args.static,
        half=args.half,
    )
    print(f"\nExport complete: {json.dumps(meta, indent=2)}")


def cmd_benchmark(args):
    """Run multi-runtime benchmark."""
    results = run_all(
        weights=args.weights,
        onnx_path=args.onnx,
        imgsz=args.imgsz,
        runs=args.runs,
        device=args.device,
    )
    print_table(results)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output}")


def cmd_serve(args):
    """Start the inference API server."""
    import uvicorn
    from src.api import create_app

    create_app(args.onnx, imgsz=args.imgsz)
    print(f"Starting server on port {args.port}")
    print(f"Model: {args.onnx}")
    uvicorn.run("src.api:app", host="127.0.0.1", port=args.port, reload=False)


def main():
    parser = argparse.ArgumentParser(description="Model Optimization + Deployment")
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Export YOLOv8 to ONNX")
    exp.add_argument("--weights", default="yolov8m.pt")
    exp.add_argument("--output", default="models/yolov8m.onnx")
    exp.add_argument("--imgsz", type=int, default=640)
    exp.add_argument("--opset", type=int, default=17)
    exp.add_argument("--no-simplify", action="store_true")
    exp.add_argument("--static", action="store_true", help="Disable dynamic axes")
    exp.add_argument("--half", action="store_true", help="FP16 export")

    bench = sub.add_parser("benchmark", help="Benchmark inference speed")
    bench.add_argument("--weights", default="yolov8m.pt")
    bench.add_argument("--onnx", required=True, help="ONNX model path")
    bench.add_argument("--imgsz", type=int, default=640)
    bench.add_argument("--runs", type=int, default=100)
    bench.add_argument("--device", default="")
    bench.add_argument("--output", default=None, help="Save results JSON")

    srv = sub.add_parser("serve", help="Start inference API")
    srv.add_argument("--onnx", required=True)
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument("--imgsz", type=int, default=640)

    args = parser.parse_args()
    {"export": cmd_export, "benchmark": cmd_benchmark, "serve": cmd_serve}[args.command](args)


if __name__ == "__main__":
    main()
