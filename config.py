"""
Centralized configuration for the DeepStream-compatible camera pipeline.

All pipeline parameters are managed here via dataclasses so they can be
easily serialized, extended, and passed to DeepStream config files later.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SourceConfig:
    """Camera / stream source configuration."""

    device_index: int = 0
    rtsp_uri: Optional[str] = None
    width: int = 1280
    height: int = 720
    fps: int = 30

    @property
    def is_rtsp(self) -> bool:
        return self.rtsp_uri is not None and self.rtsp_uri.startswith("rtsp://")

    @property
    def source_string(self) -> str:
        if self.is_rtsp:
            return self.rtsp_uri
        return self.device_index


@dataclass
class SinkConfig:
    """Output / display sink configuration."""

    enable_display: bool = True
    window_name: str = "DeepStream Pipeline — Multi-Camera Feed"
    grid_width: int = 1920
    grid_height: int = 1080
    output_path: Optional[str] = None


@dataclass
class DeepStreamConfig:
    """Placeholder config for DeepStream inference elements (unused now)."""

    infer_config: Optional[str] = None
    tracker_config: Optional[str] = None
    batch_size: int = 1
    mux_width: int = 1920
    mux_height: int = 1080


@dataclass
class InferenceConfig:
    """Configuration for inference (YOLO-World)."""

    enabled: bool = True
    model_path: str = "yolov8s-worldv2.pt"
    conf_threshold: float = 0.3
    classes: list[str] = field(default_factory=lambda: [
        "person", "face", "car", "bus", "truck", "bicycle", "motorcycle",
        "dog", "cat", "chair", "table", "laptop", "phone", "bottle", "cup",
        "backpack", "book",
    ])


@dataclass
class AnalyticsConfig:
    """Configuration for metadata / analytics engine.

    Maps to DeepStream's nvtracker + nvmsgconv + nvmsgbroker.
    """

    # Enable/disable analytics (tracking + counting + logging)
    enabled: bool = True

    # Directory to write CSV event logs (None = no file logging)
    log_dir: Optional[str] = None

    # Console summary interval in seconds
    log_interval_sec: float = 5.0


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""

    sources: list[SourceConfig] = field(default_factory=lambda: [SourceConfig()])
    source: SourceConfig = field(default_factory=SourceConfig)
    sink: SinkConfig = field(default_factory=SinkConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    deepstream: DeepStreamConfig = field(default_factory=DeepStreamConfig)
