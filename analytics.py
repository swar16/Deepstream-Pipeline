"""
Analytics engine: object tracking, counting, and event logging.

DeepStream mapping:
    CentroidTracker  → nvtracker (IOU/DeepSORT/NvDCF)
    AnalyticsEngine  → nvmsgconv + nvmsgbroker (metadata → Kafka/file)

This prototype uses simple centroid-based tracking. In DeepStream, you'd
replace this with nvtracker (NvDCF or DeepSORT) for GPU-accelerated tracking.
"""

import csv
import os
import time
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from inference import Detection, FrameMeta


# ======================================================================
# Centroid Tracker — maps to DeepStream nvtracker
# ======================================================================

class CentroidTracker:
    """Simple centroid-based multi-object tracker.

    Assigns persistent IDs to detections across frames using centroid
    distance matching. Suitable for prototyping; replace with nvtracker
    (NvDCF/DeepSORT) in DeepStream for production.
    """

    def __init__(self, max_disappeared: int = 30, max_distance: float = 80.0):
        """
        Args:
            max_disappeared: Frames before an unmatched track is removed.
            max_distance: Max pixel distance to match a detection to a track.
        """
        self._next_id = 0
        self._objects: OrderedDict[int, tuple[int, int]] = OrderedDict()
        self._disappeared: dict[int, int] = {}
        self._class_names: dict[int, str] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Match detections to existing tracks and assign track IDs.

        Args:
            detections: Current frame detections (track_id not set yet).

        Returns:
            Same detections with track_id assigned.
        """
        if len(detections) == 0:
            # Mark all existing objects as disappeared
            for obj_id in list(self._disappeared.keys()):
                self._disappeared[obj_id] += 1
                if self._disappeared[obj_id] > self.max_disappeared:
                    self._deregister(obj_id)
            return detections

        # Get centroids of current detections
        input_centroids = [det.center for det in detections]

        if len(self._objects) == 0:
            # No existing tracks — register all
            for i, det in enumerate(detections):
                track_id = self._register(input_centroids[i], det.class_name)
                det.track_id = track_id
            return detections

        # Match existing tracks to current detections via distance matrix
        obj_ids = list(self._objects.keys())
        obj_centroids = list(self._objects.values())

        # Compute pairwise distances
        dist_matrix = np.zeros((len(obj_centroids), len(input_centroids)))
        for i, oc in enumerate(obj_centroids):
            for j, ic in enumerate(input_centroids):
                dist_matrix[i, j] = math.dist(oc, ic)

        # Greedy matching: sort by distance, assign closest pairs
        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)[rows]

        used_rows: set[int] = set()
        used_cols: set[int] = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist_matrix[row, col] > self.max_distance:
                continue

            obj_id = obj_ids[row]
            self._objects[obj_id] = input_centroids[col]
            self._disappeared[obj_id] = 0
            self._class_names[obj_id] = detections[col].class_name
            detections[col].track_id = obj_id

            used_rows.add(row)
            used_cols.add(col)

        # Handle unmatched existing tracks
        for row in range(len(obj_centroids)):
            if row not in used_rows:
                obj_id = obj_ids[row]
                self._disappeared[obj_id] += 1
                if self._disappeared[obj_id] > self.max_disappeared:
                    self._deregister(obj_id)

        # Handle unmatched new detections
        for col in range(len(input_centroids)):
            if col not in used_cols:
                track_id = self._register(input_centroids[col], detections[col].class_name)
                detections[col].track_id = track_id

        return detections

    @property
    def active_tracks(self) -> dict[int, str]:
        """Return {track_id: class_name} for all active tracks."""
        return {oid: self._class_names.get(oid, "?") for oid in self._objects}

    def _register(self, centroid: tuple[int, int], class_name: str) -> int:
        obj_id = self._next_id
        self._objects[obj_id] = centroid
        self._disappeared[obj_id] = 0
        self._class_names[obj_id] = class_name
        self._next_id += 1
        return obj_id

    def _deregister(self, obj_id: int) -> None:
        del self._objects[obj_id]
        del self._disappeared[obj_id]
        self._class_names.pop(obj_id, None)


# ======================================================================
# AnalyticsEngine — maps to DeepStream nvmsgconv + nvmsgbroker
# ======================================================================

class AnalyticsEngine:
    """Per-stream object counting, tracking, and event logging.

    In DeepStream, this maps to:
        - nvmsgconv (converting metadata to a schema)
        - nvmsgbroker (publishing to Kafka / file / cloud)
    """

    def __init__(
        self,
        num_streams: int = 1,
        log_dir: Optional[str] = None,
        log_interval_sec: float = 5.0,
    ):
        """
        Args:
            num_streams: Number of camera streams.
            log_dir: Directory to write CSV event logs. None = no file logging.
            log_interval_sec: How often to write summary logs to console.
        """
        self._trackers: dict[int, CentroidTracker] = {
            i: CentroidTracker() for i in range(num_streams)
        }
        self._counts: dict[int, dict[str, int]] = {i: {} for i in range(num_streams)}
        self._total_objects_seen: dict[int, int] = {i: 0 for i in range(num_streams)}
        self._log_dir = log_dir
        self._log_interval = log_interval_sec
        self._last_log_time = time.time()
        self._csv_writers: dict[int, csv.writer] = {}
        self._csv_files: dict[int, object] = {}
        self._frame_count: dict[int, int] = {i: 0 for i in range(num_streams)}

        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            for sid in range(num_streams):
                fpath = os.path.join(log_dir, f"stream_{sid}_events.csv")
                f = open(fpath, "w", newline="")
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "stream_id", "frame_number",
                    "track_id", "class_name", "confidence",
                    "x1", "y1", "x2", "y2", "event",
                ])
                self._csv_files[sid] = f
                self._csv_writers[sid] = writer
            print(f"[Analytics] Logging events to: {log_dir}")

    def process(self, frame_meta: FrameMeta) -> FrameMeta:
        """Process frame metadata: track objects, update counts, log events.

        Args:
            frame_meta: Metadata from inference for one frame.

        Returns:
            Updated FrameMeta with track IDs assigned.
        """
        sid = frame_meta.stream_id
        self._frame_count[sid] = self._frame_count.get(sid, 0) + 1
        frame_meta.frame_number = self._frame_count[sid]

        # Get or create tracker for this stream
        if sid not in self._trackers:
            self._trackers[sid] = CentroidTracker()
            self._counts[sid] = {}
            self._total_objects_seen[sid] = 0

        tracker = self._trackers[sid]

        # Track objects (assigns track_id to each detection)
        tracked_detections = tracker.update(frame_meta.detections)
        frame_meta.detections = tracked_detections

        # Update per-class counts
        self._counts[sid] = frame_meta.count_by_class()

        # Update total unique objects seen
        self._total_objects_seen[sid] = tracker._next_id

        # Log to CSV
        if sid in self._csv_writers:
            for det in frame_meta.detections:
                self._csv_writers[sid].writerow([
                    f"{frame_meta.timestamp:.3f}",
                    sid,
                    frame_meta.frame_number,
                    det.track_id,
                    det.class_name,
                    f"{det.confidence:.3f}",
                    *det.bbox,
                    "detected",
                ])

        # Periodic console summary
        now = time.time()
        if now - self._last_log_time >= self._log_interval:
            self._print_summary()
            self._last_log_time = now

        return frame_meta

    def get_stream_stats(self, stream_id: int) -> dict:
        """Get current stats for a stream."""
        return {
            "current_counts": self._counts.get(stream_id, {}),
            "total_unique": self._total_objects_seen.get(stream_id, 0),
            "active_tracks": len(self._trackers[stream_id].active_tracks)
                if stream_id in self._trackers else 0,
            "frame_number": self._frame_count.get(stream_id, 0),
        }

    def close(self) -> None:
        """Flush and close all CSV files."""
        for f in self._csv_files.values():
            f.flush()
            f.close()
        self._csv_files.clear()
        self._csv_writers.clear()
        print("[Analytics] Logs flushed and closed.")

    def _print_summary(self) -> None:
        """Print a brief analytics summary to console."""
        for sid in sorted(self._counts.keys()):
            counts = self._counts[sid]
            if not counts:
                continue
            items = ", ".join(f"{cls}: {n}" for cls, n in sorted(counts.items()))
            total = self._total_objects_seen.get(sid, 0)
            print(f"[Analytics] Stream {sid} | Now: {items} | Unique IDs seen: {total}")


# ======================================================================
# OSD (On-Screen Display) — maps to DeepStream nvosd
# ======================================================================

def draw_analytics_overlay(
    frame: np.ndarray,
    frame_meta: FrameMeta,
    stream_stats: dict,
) -> np.ndarray:
    """Draw analytics info (counts, track IDs) on a frame.

    In DeepStream, this maps to nvosd (on-screen display).

    Args:
        frame: The annotated frame (already has YOLO bounding boxes).
        frame_meta: Metadata with tracked detections.
        stream_stats: Dict from AnalyticsEngine.get_stream_stats().

    Returns:
        Frame with analytics overlay drawn.
    """
    h, w = frame.shape[:2]

    # -- Draw track IDs on each detection --------------------------------
    for det in frame_meta.detections:
        if det.track_id >= 0:
            cx, cy = det.center
            label = f"ID:{det.track_id}"
            cv2.putText(
                frame, label,
                (cx - 15, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2,
            )

    # -- Draw summary panel (top-right) ----------------------------------
    counts = stream_stats.get("current_counts", {})
    total_unique = stream_stats.get("total_unique", 0)
    active = stream_stats.get("active_tracks", 0)

    lines = [
        f"Objects: {frame_meta.object_count}  Active IDs: {active}",
        f"Unique seen: {total_unique}",
        f"Inference: {frame_meta.inference_time_ms:.0f}ms",
    ]
    # Add per-class counts
    for cls, cnt in sorted(counts.items()):
        lines.append(f"  {cls}: {cnt}")

    # Background rectangle
    panel_w = 280
    panel_h = 25 + len(lines) * 22
    x0 = w - panel_w - 10
    y0 = 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Text
    for i, line in enumerate(lines):
        cv2.putText(
            frame, line,
            (x0 + 8, y0 + 20 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 200), 1,
        )

    return frame
