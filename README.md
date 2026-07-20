# 🚗 Autonomous Driving — Real-Time Perception System

Real-time lane line marking detection and YOLOv8 object perception for autonomous driving.

An end-to-end autonomous vehicle perception pipeline combining classical computer vision (Canny edge detection & Hough line transforms) with deep learning object detection (**YOLOv8**). Served through a high-performance Flask web application with live webcam streaming and asynchronous background video processing.

[![Source Code](https://img.shields.io/badge/💻%20Source%20Code-github.com%2Ftarun05--design%2FLane--Object--Detection-46E3B7?style=for-the-badge&logo=github&logoColor=black)](https://github.com/tarun05-design/Lane-Object-Detection)

![python](https://img.shields.io/badge/python-3.10+-blue?style=flat&logo=python) ![pytorch](https://img.shields.io/badge/pytorch-2.3+-red?style=flat&logo=pytorch) ![yolov8](https://img.shields.io/badge/model-yolov8-cyan?style=flat) ![opencv](https://img.shields.io/badge/cv-opencv-purple?style=flat&logo=opencv) ![docker](https://img.shields.io/badge/docker-containerized-blue?style=flat&logo=docker) ![license](https://img.shields.io/badge/license-MIT-green?style=flat)

---

## ⚡ Technical Highlights & Benchmarks

- **Hybrid Perception Pipeline**: Merges classical geometry-based lane detection with deep learning object classification into a unified frame-by-frame rendering loop.
- **High Throughput Processing (30+ FPS)**: Reaches **50–100+ FPS** on NVIDIA CUDA GPUs (via FP16 half-precision inference) and **15–30 FPS** on multi-core CPUs.
- **Non-Blocking Threaded Capture**: Multi-threaded video reader prevents frame-drop bottlenecks during camera feed acquisition and file decoding.
- **Microservice API Architecture**: RESTful endpoints (`/upload`, `/status/<job_id>`, `/video_feed`, `/health`) for easy deployment into distributed robotics systems or edge nodes.

---

## 🛠️ Tech Stack & System Components

| Subsystem | Technology | Purpose |
|---|---|---|
| **Deep Learning Inference** | [PyTorch](https://pytorch.org/), [Ultralytics YOLOv8](https://docs.ultralytics.com/) | Real-time object detection (vehicles, pedestrians, traffic signals) |
| **Computer Vision Engine** | [OpenCV](https://opencv.org/), [NumPy](https://numpy.org/) | Gaussian blur, Canny edge detection, Region of Interest masking, Hough lines |
| **Backend & Streaming** | [Flask](https://flask.palletsprojects.com/), Gunicorn | Web application server & MJPEG live video stream endpoint |
| **Concurrency & Profiling** | Python `threading`, FPS Meter | Asynchronous frame buffer capture & real-time FPS telemetry HUD |
| **Containerization** | [Docker](https://www.docker.com/), Docker Compose | Multistage build with CUDA runtime and CPU fallback profiles |

---

## 🏗️ Computer Vision & Deep Learning Pipeline

```mermaid
flowchart TD
    A["Frame Source: Uploaded Video / Live Webcam"] --> B["Threaded Video Processor"]
    B --> C["Resizing Engine: 640px Standardized Width"]
    C --> D1["Classical CV Lane Pipeline"]
    C --> D2["YOLOv8 Deep Learning Object Pipeline"]
    
    subgraph Lane_Detection ["Lane Detection"]
        E1["Grayscale & Gaussian Blur"] --> E2["Canny Edge Extractor"]
        E2 --> E3["Polygonal Region of Interest Mask"]
        E3 --> E4["Hough Line Transform & Polynomial Fit"]
    end
    
    subgraph Object_Detection ["Object Detection"]
        F1["Tensor Transformation FP16/FP32"] --> F2["YOLOv8 Engine Inference"]
        F2 --> F3["NMS & Relevant COCO Filter"]
    end

    D1 --> G["Frame Synthesizer & HUD Renderer"]
    D2 --> G
    G --> H["Flask Web HUD / MJPEG Stream Engine"]
```

---

## 📁 Repository Structure

```tree
Lane-Object-Detection/
├── app.py                       # Flask application & streaming server
├── config.py                    # Centralized parameters & CUDA device selector
├── lane_detection/
│   └── lane_detector.py         # Classical CV lane detection pipeline
├── object_detection/
│   └── object_detector.py       # PyTorch YOLOv8 wrapper & NMS filter
├── utils/
│   ├── frame_processor.py       # Pipeline synthesis & bounding box renderer
│   ├── video_stream.py          # Asynchronous threaded frame reader
│   └── fps_meter.py             # Rolling FPS calculator
├── static/ & templates/         # Dashboard UI assets (HUD CSS / JS)
├── Dockerfile & docker-compose.yml # Container configurations
├── requirements.txt             # Dependency manifest
└── README.md                    # System documentation
```

---

## 🚀 Quick Start & Local Setup

### 1. Clone Repository & Environment

```bash
git clone https://github.com/tarun05-design/Lane-Object-Detection.git
cd Lane-Object-Detection

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS / Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### 2. Install PyTorch & Dependencies

**CPU Setup:**
```bash
pip install -r requirements.txt
```

**GPU (CUDA 12.1) Setup:**
```bash
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 3. Launch Flask Server

```bash
python app.py
```
Open **`http://localhost:5000`** in your browser.

---

## 📡 REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `GET /` | `GET` | Dashboard Web Interface (Upload & Webcam feed) |
| `POST /upload` | `POST` | Upload driving video file (`.mp4`, `.avi`, `.mov`) for asynchronous processing |
| `GET /status/<job_id>` | `GET` | Poll processing progress and status of background video jobs |
| `GET /video_feed` | `GET` | Live MJPEG stream endpoint for real-time webcam lane & object detection |
| `GET /health` | `GET` | Health check endpoint returning model readiness and device (CPU/CUDA) |

---

## 🐳 Docker Deployment

### CPU Container Mode
```bash
docker compose up --build perception-cpu
```

### GPU Container Mode (NVIDIA Container Toolkit required)
```bash
docker compose --profile gpu up --build perception-gpu
```

---

## 👤 Author & Connect

**Tarun P** — Machine Learning & Full Stack Developer
- 🌐 Portfolio: [tarun-portfolio.vercel.app](https://tarun-portfolio.vercel.app)
- 🐙 GitHub: [@tarun05-design](https://github.com/tarun05-design)
- 📧 Email: [tarunparthasarathy65@gmail.com](mailto:tarunparthasarathy65@gmail.com)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
