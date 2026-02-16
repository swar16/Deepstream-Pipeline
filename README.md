# DeepStream-Compatible Camera Feed Pipeline

A GStreamer-based camera feed pipeline built in Python, designed for seamless migration to **NVIDIA DeepStream 8.0**.

## Features

- **USB camera** support (auto-detects platform: Windows / Linux / macOS)
- **RTSP stream** support via `uridecodebin`
- Configurable **resolution and framerate**
- **Modular architecture** — drop-in DeepStream elements when ready
- Clean **CLI interface** with argument parsing

## Prerequisites

### GStreamer Runtime

| Platform | Install |
|----------|---------|
| **Windows** | Download from [gstreamer.freedesktop.org](https://gstreamer.freedesktop.org/download/) — install both runtime and development. Add `C:\gstreamer\1.0\msvc_x86_64\bin` to your `PATH`. |
| **Ubuntu** | `sudo apt install gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly libgstreamer1.0-dev libgirepository1.0-dev` |
| **macOS** | `brew install gstreamer gst-plugins-base gst-plugins-good pygobject3` |

### Python

- Python 3.10+ (DeepStream 8.0 uses 3.12)

## Installation

```bash
# Clone / navigate to this directory
cd deepstream-pipeline

# Create virtual environment (recommended)
python -m venv .venv

# Activate
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Default USB camera (device 0, 1280×720 @ 30fps)
python main.py

# Specific USB camera
python main.py --source 1

# Custom resolution and framerate
python main.py --width 1920 --height 1080 --fps 60

# RTSP stream
python main.py --source rtsp://192.168.1.100:554/stream

# Headless mode (no display window)
python main.py --no-display
```

Press **Ctrl+C** to stop the pipeline gracefully.

## Project Structure

```
deepstream-pipeline/
├── config.py          # Dataclass-based configuration
├── pipeline.py        # GStreamer pipeline builder
├── main.py            # CLI entry point
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## DeepStream 8.0 Migration

When moving to an NVIDIA DeepStream 8.0 environment (Ubuntu 24.04 + NVIDIA GPU):

1. Install DeepStream SDK 8.0 and `deepstream_python_apps`
2. In `pipeline.py`, swap the basic pipeline:

```
source → capsfilter → videoconvert → autovideosink
```

with the DeepStream pipeline:

```
source → nvstreammux → nvinfer → nvtracker → nvosd → nveglglessink
```

3. Fill in `DeepStreamConfig` fields in `config.py` with your model and tracker configs
4. The `PipelineConfig` dataclass and CLI interface remain unchanged

## License

MIT
