"""
app.py
------
Flask web application tying the lane-detection and object-detection
pipeline to two input modes:

  1. Video upload  -> processed asynchronously in a background thread,
                      progress polled via /status/<job_id>, result
                      downloadable/streamable once finished.
  2. Live webcam   -> MJPEG stream served from /video_feed, processed
                      frame-by-frame in real time (target: 30+ FPS).

Run directly for local development:
    python app.py

Run in production with Gunicorn (see README / Dockerfile):
    gunicorn -w 1 --threads 8 -b 0.0.0.0:5000 app:app

NOTE on workers: keep `-w 1` (a single process) unless each worker has its
own GPU/model budget — the YOLO model is loaded once per process and is
not free to duplicate. Concurrency within a worker is handled with
threads, which is sufficient because inference releases the GIL during
the underlying C/CUDA calls.
"""

import os
import uuid
import threading
import time
from datetime import datetime, timezone

import cv2
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

from config import config
from utils import FrameProcessor, ThreadedVideoStream

app = Flask(__name__)
app.config.from_object(config)
os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(config.OUTPUT_FOLDER, exist_ok=True)

# ---------------------------------------------------------------------
# Shared, process-wide state
# ---------------------------------------------------------------------
# The YOLO model + lane detector are expensive to construct (model load,
# CUDA warm-up), so a single FrameProcessor is shared across requests.
# Ultralytics inference is thread-safe for sequential calls; we still
# guard it with a lock so the webcam stream and an in-flight upload job
# never call .predict() concurrently on the same model instance.
_processor_lock = threading.Lock()
frame_processor = FrameProcessor()

# In-memory job tracking for uploaded-video processing.
# For a multi-process/multi-machine deployment, swap this dict for Redis.
jobs = {}
jobs_lock = threading.Lock()

# Single shared webcam stream + lock so multiple browser tabs share one
# physical camera instead of each opening their own cv2.VideoCapture.
_webcam_stream = None
_webcam_lock = threading.Lock()
_webcam_clients = 0


def allowed_video(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_VIDEO_EXTENSIONS
    )


# ---------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------
# Video upload workflow
# ---------------------------------------------------------------------
@app.route("/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"error": "No file part named 'video' in request"}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_video(file.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed: {sorted(config.ALLOWED_VIDEO_EXTENSIONS)}"
        }), 400

    job_id = uuid.uuid4().hex
    safe_name = secure_filename(file.filename)
    input_path = os.path.join(config.UPLOAD_FOLDER, f"{job_id}_{safe_name}")
    file.save(input_path)

    output_name = f"{job_id}_processed.mp4"
    output_path = os.path.join(config.OUTPUT_FOLDER, output_name)

    with jobs_lock:
        jobs[job_id] = {
            "status": "processing",
            "progress": 0,
            "output_file": output_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "error": None,
        }

    thread = threading.Thread(
        target=_process_video_job,
        args=(job_id, input_path, output_path),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id, "status": "processing"}), 202


def _process_video_job(job_id, input_path, output_path):
    """Runs in a background thread: decode -> perception pipeline -> encode."""
    try:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise IOError("Could not open uploaded video for reading")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        # Local processor instance so a long-running upload job never
        # blocks (or is blocked by) the live webcam stream's model calls.
        local_processor = FrameProcessor()

        writer = None
        frame_idx = 0
        start_time = time.time()

        while True:
            grabbed, frame = cap.read()
            if not grabbed:
                break

            annotated, _ = local_processor.process(frame, draw_fps=True)

            if writer is None:
                h, w = annotated.shape[:2]
                for codec in ["avc1", "H264", "mp4v"]:
                    fourcc = cv2.VideoWriter_fourcc(*codec)
                    writer = cv2.VideoWriter(output_path, fourcc, src_fps, (w, h))
                    if writer.isOpened():
                        break

            writer.write(annotated)
            frame_idx += 1

            if frame_idx % 5 == 0 or frame_idx == total_frames:
                progress = min(99, int(frame_idx / total_frames * 100))
                with jobs_lock:
                    jobs[job_id]["progress"] = progress

        cap.release()
        if writer is not None:
            writer.release()

        elapsed = time.time() - start_time
        processing_fps = frame_idx / elapsed if elapsed > 0 else 0.0

        with jobs_lock:
            jobs[job_id].update(
                status="done",
                progress=100,
                processing_fps=round(processing_fps, 1),
                frame_count=frame_idx,
            )

    except Exception as exc:  # noqa: BLE001 - surface any failure to the client
        with jobs_lock:
            jobs[job_id].update(status="error", error=str(exc))
    finally:
        # Clean up the raw upload once processing is done to save disk space.
        if os.path.exists(input_path):
            try:
                os.remove(input_path)
            except OSError:
                pass


@app.route("/status/<job_id>")
def job_status(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        return jsonify({"error": "Unknown job_id"}), 404

    response = dict(job)
    if job["status"] == "done":
        response["download_url"] = url_for("download_file", filename=job["output_file"])
        response["video_url"] = url_for("serve_output", filename=job["output_file"])
    return jsonify(response)


@app.route("/download/<path:filename>")
def download_file(filename):
    return send_from_directory(
        config.OUTPUT_FOLDER, filename, as_attachment=True
    )


@app.route("/output/<path:filename>")
def serve_output(filename):
    """Serves the processed video inline (for the <video> preview player)."""
    return send_from_directory(config.OUTPUT_FOLDER, filename, as_attachment=False)


# ---------------------------------------------------------------------
# Live webcam workflow
# ---------------------------------------------------------------------
def _get_webcam_stream():
    global _webcam_stream, _webcam_clients
    with _webcam_lock:
        if _webcam_stream is None:
            _webcam_stream = ThreadedVideoStream(config.WEBCAM_INDEX).start()
            frame_processor.reset()
        _webcam_clients += 1
    return _webcam_stream


def _release_webcam_stream():
    global _webcam_stream, _webcam_clients
    with _webcam_lock:
        _webcam_clients = max(0, _webcam_clients - 1)
        if _webcam_clients == 0 and _webcam_stream is not None:
            _webcam_stream.stop()
            _webcam_stream = None


def _mjpeg_generator():
    stream = _get_webcam_stream()
    try:
        while True:
            grabbed, frame = stream.read()
            if not grabbed or frame is None:
                time.sleep(0.05)
                continue

            with _processor_lock:
                annotated, _ = frame_processor.process(frame, draw_fps=True)

            ok, buffer = cv2.imencode(
                ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY]
            )
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        _release_webcam_stream()


@app.route("/video_feed")
def video_feed():
    return Response(
        _mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/webcam_status")
def webcam_status():
    """Lets the frontend confirm a camera is actually reachable before
    rendering the <img> stream (avoids a broken-image icon)."""
    try:
        test = cv2.VideoCapture(config.WEBCAM_INDEX)
        ok = test.isOpened()
        test.release()
        return jsonify({"available": ok})
    except Exception:
        return jsonify({"available": False})


# ---------------------------------------------------------------------
# Health check (useful for Docker/cloud load balancer probes)
# ---------------------------------------------------------------------
@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "device": config.DEVICE,
        "half_precision": config.USE_HALF_PRECISION,
    })


if __name__ == "__main__":
    # threaded=True lets Flask's dev server handle the webcam stream and
    # an upload request concurrently. Use Gunicorn (see README) in production.
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG, threaded=True)
