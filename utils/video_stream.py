"""
utils/video_stream.py
----------------------
Threaded video capture wrapper.

cv2.VideoCapture.read() blocks on I/O (webcam driver / file decode). If the
main thread does capture -> process -> encode sequentially, I/O wait time
directly subtracts from achievable FPS. Running capture on its own thread
lets the processing pipeline always grab the most recently decoded frame
instead of waiting on the camera/codec, which is the single biggest lever
for hitting real-time performance on modest hardware.
"""

import threading
import time
import cv2


class ThreadedVideoStream:
    """Continuously reads frames from a camera or video file in a
    background thread so consumers never block on I/O."""

    def __init__(self, source=0, queue_latest_only=True):
        self.source = source
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise IOError(f"Cannot open video source: {source}")

        self.grabbed, self.frame = self.capture.read()
        self.queue_latest_only = queue_latest_only
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return self

    def _update(self):
        while self.running:
            grabbed, frame = self.capture.read()
            if not grabbed:
                # End of file (uploaded video) or camera dropped — stop cleanly.
                self.running = False
                break
            with self.lock:
                self.grabbed, self.frame = grabbed, frame

    def read(self):
        with self.lock:
            return self.grabbed, self.frame.copy() if self.frame is not None else None

    def get(self, prop_id):
        return self.capture.get(prop_id)

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.capture.release()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
