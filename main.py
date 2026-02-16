"""
Entry point for the DeepStream-compatible multi-camera pipeline.

Usage:
    # Single USB camera (default device 1)
    python main.py

    # Multiple cameras
    python main.py --source 1 --source 2

    # With event logging to files
    python main.py --source 1 --log-dir ./logs

    # Without analytics or inference
    python main.py --source 1 --no-inference --no-analytics
"""

import argparse
import signal
import sys

from config import (
    PipelineConfig, SourceConfig, SinkConfig,
    InferenceConfig, AnalyticsConfig,
)
from pipeline import MultiCameraPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DeepStream-compatible multi-camera pipeline (OpenCV + YOLO-World + Analytics)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py                                       # USB camera 1\n"
            "  python main.py --source 1 --source 2                 # Two cameras\n"
            "  python main.py --source 1 --log-dir ./logs           # Log events to CSV\n"
            "  python main.py --source 1 --no-analytics             # No tracking/counting\n"
        ),
    )
    parser.add_argument(
        "--source", action="append", default=None,
        help="Camera index or RTSP URI. Repeat for multi-cam: --source 1 --source 2",
    )
    parser.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Capture height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Framerate (default: 30)")
    parser.add_argument("--no-display", action="store_true", help="Disable display window")
    parser.add_argument("--no-inference", action="store_true", help="Disable YOLO-World inference")
    parser.add_argument("--no-analytics", action="store_true", help="Disable tracking/counting/logging")
    parser.add_argument(
        "--log-dir", default=None,
        help="Directory to write CSV event logs (default: no file logging)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw_sources = args.source or ["0"]

    # Build source configs
    source_configs: list[SourceConfig] = []
    for src_str in raw_sources:
        src_cfg = SourceConfig(width=args.width, height=args.height, fps=args.fps)

        if src_str.startswith("rtsp://"):
            src_cfg.rtsp_uri = src_str
            print(f"[Main] Source {len(source_configs)}: RTSP → {src_str}")
        else:
            try:
                src_cfg.device_index = int(src_str)
            except ValueError:
                print(f"[Main] ERROR: --source '{src_str}' must be an integer or rtsp:// URI")
                sys.exit(1)
            print(f"[Main] Source {len(source_configs)}: USB camera #{src_cfg.device_index}")

        source_configs.append(src_cfg)

    print(f"[Main] {len(source_configs)} source(s) | {args.width}×{args.height} @ {args.fps}fps")

    # Build config
    config = PipelineConfig(
        sources=source_configs,
        sink=SinkConfig(enable_display=not args.no_display),
        inference=InferenceConfig(enabled=not args.no_inference),
        analytics=AnalyticsConfig(
            enabled=not args.no_analytics,
            log_dir=args.log_dir,
        ),
    )

    # Build and start pipeline
    pipeline = MultiCameraPipeline(config)

    def _shutdown(signum, frame):
        print(f"\n[Main] Received signal {signum}, shutting down…")
        pipeline.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _shutdown)

    pipeline.start()


if __name__ == "__main__":
    main()
