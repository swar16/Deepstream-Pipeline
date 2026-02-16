"""
Multi-camera OpenCV pipeline with threaded capture, inference, and analytics.

Architecture (maps to DeepStream):

    Current (OpenCV prototype):
        N × CameraStream threads → process_frame() → analytics → OSD → grid display

    Future (DeepStream 8.0):
        N × sources → nvstreammux → nvinfer → nvtracker → nvosd → tiler → sink
"""

import sys
import math
import time
import platform
import threading
from typing import Optional

import cv2
import numpy as np

from config import PipelineConfig, SourceConfig
from inference import ObjectDetector, FrameMeta
from analytics import AnalyticsEngine, draw_analytics_overlay


# ======================================================================
# CameraStream — one thread per camera source
# ======================================================================

class CameraStream:
    """Threaded video capture from a single camera or RTSP stream.

    In DeepStream, each CameraStream maps to one input pad on nvstreammux.
    """

    def __init__(self, stream_id: int, source_cfg: SourceConfig) -> None:
        self.stream_id = stream_id
        self.source_cfg = source_cfg
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_count = 0
        self._fps_actual = 0.0

    @property
    def label(self) -> str:
        src = self.source_cfg
        if src.is_rtsp:
            return f"Stream {self.stream_id} (RTSP)"
        return f"Stream {self.stream_id} (cam:{src.device_index})"

    # -- lifecycle -------------------------------------------------------

    def start(self) -> bool:
        """Open the capture device and start the reader thread."""
        source = self.source_cfg.source_string

        if isinstance(source, int) and platform.system() == "Windows":
            # Try multiple backends — camera availability varies by driver
            for backend, name in [
                (cv2.CAP_DSHOW, "DirectShow"),
                (cv2.CAP_MSMF, "MSMF"),
                (cv2.CAP_ANY, "Default"),
            ]:
                self._cap = cv2.VideoCapture(source, backend)
                if self._cap.isOpened():
                    print(f"[{self.label}] Opened via {name} backend")
                    break
                self._cap.release()
        else:
            self._cap = cv2.VideoCapture(source)

        if not self._cap or not self._cap.isOpened():
            print(f"[{self.label}] ERROR: Could not open source '{source}'")
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.source_cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.source_cfg.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.source_cfg.fps)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[{self.label}] Opened: {actual_w}×{actual_h}")

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    # -- internal --------------------------------------------------------

    def _capture_loop(self) -> None:
        t0 = time.time()
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                if self.source_cfg.is_rtsp:
                    time.sleep(0.05)
                    continue
                else:
                    print(f"[{self.label}] Stream ended or camera disconnected")
                    break

            with self._lock:
                self._frame = frame
                self._frame_count += 1

            elapsed = time.time() - t0
            if elapsed >= 1.0:
                self._fps_actual = self._frame_count / elapsed
                self._frame_count = 0
                t0 = time.time()


# ======================================================================
# MultiCameraPipeline — orchestrator
# ======================================================================

class MultiCameraPipeline:
    """Manages multiple CameraStreams with inference + analytics + grid display.

    DeepStream mapping:
        nvstreammux → nvinfer → nvtracker → nvosd → nvmultistreamtiler → sink
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._streams: list[CameraStream] = []
        self._detector: Optional[ObjectDetector] = None
        self._analytics: Optional[AnalyticsEngine] = None
        self._running = False

        # Initialize shared detector
        if self.config.inference.enabled:
            try:
                self._detector = ObjectDetector(
                    model_path=self.config.inference.model_path,
                    conf_threshold=self.config.inference.conf_threshold,
                    classes=self.config.inference.classes,
                )
            except Exception as e:
                print(f"[Pipeline] WARNING: Detector failed to load. {e}")

    def start(self) -> None:
        """Start all camera streams and enter the display loop."""
        sources = self.config.sources

        if not sources:
            print("[Pipeline] FATAL: No sources configured")
            sys.exit(1)

        print(f"[Pipeline] Starting {len(sources)} stream(s)…")

        for idx, src_cfg in enumerate(sources):
            stream = CameraStream(stream_id=idx, source_cfg=src_cfg)
            if stream.start():
                self._streams.append(stream)
            else:
                print(f"[Pipeline] WARNING: Skipping stream {idx} (failed to open)")

        if not self._streams:
            print("[Pipeline] FATAL: No streams could be opened")
            sys.exit(1)

        # Initialize analytics engine
        if self.config.analytics.enabled:
            self._analytics = AnalyticsEngine(
                num_streams=len(self._streams),
                log_dir=self.config.analytics.log_dir,
                log_interval_sec=self.config.analytics.log_interval_sec,
            )
            print(f"[Pipeline] Analytics enabled (tracking + counting)")

        print(f"[Pipeline] ▶  {len(self._streams)} stream(s) active — press 'q' to stop")
        self._running = True
        self._display_loop()

    def stop(self) -> None:
        self._running = False
        for stream in self._streams:
            stream.stop()
        self._streams.clear()
        if self._analytics:
            self._analytics.close()
            self._analytics = None
        cv2.destroyAllWindows()
        print("[Pipeline] ⏹  Stopped")

    # -- display loop ----------------------------------------------------

    def _display_loop(self) -> None:
        fps_target = self.config.sources[0].fps if self.config.sources else 30
        frame_delay = max(1, int(1000 / fps_target))

        try:
            while self._running:
                frames: list[Optional[np.ndarray]] = []

                for stream in self._streams:
                    frame = stream.read()
                    if frame is not None:
                        frame = self._process_frame(frame, stream.stream_id)
                    frames.append(frame)

                # Compose grid
                grid = self._compose_grid(frames)
                if grid is not None and self.config.sink.enable_display:
                    cv2.imshow(self.config.sink.window_name, grid)

                    if cv2.waitKey(frame_delay) & 0xFF == ord("q"):
                        print("[Pipeline] 'q' pressed — stopping")
                        break

        except KeyboardInterrupt:
            print("\n[Pipeline] Interrupted")
        finally:
            self.stop()

    def _process_frame(self, frame: np.ndarray, stream_id: int) -> np.ndarray:
        """Run inference → tracking → analytics → OSD on a single frame."""
        meta = None

        # Inference
        if self._detector:
            frame, meta = self._detector.detect(frame, stream_id=stream_id)

        # Analytics (tracking + counting + logging)
        if self._analytics and meta:
            meta = self._analytics.process(meta)

            # OSD overlay (counts, track IDs)
            stats = self._analytics.get_stream_stats(stream_id)
            frame = draw_analytics_overlay(frame, meta, stats)

        return frame

    # -- grid compositing ------------------------------------------------

    def _compose_grid(self, frames: list[Optional[np.ndarray]]) -> Optional[np.ndarray]:
        """Arrange frames into an NxN grid (maps to nvmultistreamtiler)."""
        n = len(frames)
        if n == 0:
            return None

        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)

        cell_w = self.config.sink.grid_width // cols
        cell_h = self.config.sink.grid_height // rows

        grid = np.zeros((self.config.sink.grid_height, self.config.sink.grid_width, 3), dtype=np.uint8)

        for idx, frame in enumerate(frames):
            row = idx // cols
            col = idx % cols
            y0 = row * cell_h
            x0 = col * cell_w

            if frame is not None:
                resized = cv2.resize(frame, (cell_w, cell_h))
                cv2.putText(
                    resized, self._streams[idx].label,
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
            else:
                resized = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
                cv2.putText(
                    resized, f"Stream {idx}: No signal",
                    (10, cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
                )

            grid[y0 : y0 + cell_h, x0 : x0 + cell_w] = resized

        return grid


# Backward compatibility
class CameraPipeline(MultiCameraPipeline):
    pass
