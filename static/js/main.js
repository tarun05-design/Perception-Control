/**
 * main.js — Perception Console frontend logic
 * Handles: mode tab switching, drag/drop upload, job-progress polling,
 * result playback, and the live webcam MJPEG stream toggle.
 */

(() => {
  "use strict";

  // ------------------------------------------------------------------
  // Mode tabs
  // ------------------------------------------------------------------
  const modeButtons = document.querySelectorAll(".mode-btn");
  const panels = {
    upload: document.getElementById("panel-upload"),
    webcam: document.getElementById("panel-webcam"),
  };

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      modeButtons.forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      const mode = btn.dataset.mode;
      Object.entries(panels).forEach(([key, el]) => {
        el.hidden = key !== mode;
      });
      if (mode !== "webcam") stopWebcam();
    });
  });

  // ------------------------------------------------------------------
  // Device status badge
  // ------------------------------------------------------------------
  fetch("/health")
    .then((r) => r.json())
    .then((data) => {
      const dot = document.getElementById("device-dot");
      const label = document.getElementById("device-label");
      const isGpu = data.device === "cuda";
      dot.classList.add(isGpu ? "gpu" : "cpu");
      label.textContent = isGpu
        ? `GPU (CUDA, FP16) — ${data.device}`
        : `CPU inference — ${data.device}`;
    })
    .catch(() => {
      document.getElementById("device-label").textContent = "device status unavailable";
    });

  // ------------------------------------------------------------------
  // Upload workflow
  // ------------------------------------------------------------------
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const fileChip = document.getElementById("file-chip");
  const fileChipName = document.getElementById("file-chip-name");
  const fileChipClear = document.getElementById("file-chip-clear");
  const runBtn = document.getElementById("run-btn");
  const progressBlock = document.getElementById("progress-block");
  const progressFill = document.getElementById("progress-fill");
  const progressPct = document.getElementById("progress-pct");
  const progressLabel = document.getElementById("progress-label");
  const resultBlock = document.getElementById("result-block");
  const resultVideo = document.getElementById("result-video");
  const resultFps = document.getElementById("result-fps");
  const downloadBtn = document.getElementById("download-btn");

  let selectedFile = null;
  let pollTimer = null;

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) setFile(fileInput.files[0]);
  });

  fileChipClear.addEventListener("click", (e) => {
    e.stopPropagation();
    selectedFile = null;
    fileInput.value = "";
    fileChip.hidden = true;
    runBtn.disabled = true;
  });

  function setFile(file) {
    selectedFile = file;
    fileChipName.textContent = `${file.name}  ·  ${(file.size / (1024 * 1024)).toFixed(1)} MB`;
    fileChip.hidden = false;
    runBtn.disabled = false;
    resultBlock.hidden = true;
  }

  runBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    runBtn.disabled = true;
    resultBlock.hidden = true;
    progressBlock.hidden = false;
    progressFill.style.width = "0%";
    progressPct.textContent = "0%";
    progressLabel.textContent = "Uploading…";

    const formData = new FormData();
    formData.append("video", selectedFile);

    try {
      const res = await fetch("/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");

      progressLabel.textContent = "Processing frame-by-frame…";
      pollStatus(data.job_id);
    } catch (err) {
      progressLabel.textContent = `Error: ${err.message}`;
      runBtn.disabled = false;
    }
  });

  function pollStatus(jobId) {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
      try {
        const res = await fetch(`/status/${jobId}`);
        const data = await res.json();

        if (data.status === "processing") {
          progressFill.style.width = `${data.progress}%`;
          progressPct.textContent = `${data.progress}%`;
        } else if (data.status === "done") {
          clearInterval(pollTimer);
          progressFill.style.width = "100%";
          progressPct.textContent = "100%";
          progressLabel.textContent = "Done";
          resultVideo.src = data.video_url;
          downloadBtn.href = data.download_url;
          resultFps.textContent = data.processing_fps
            ? `${data.processing_fps} FPS avg (server-side)`
            : "";
          resultBlock.hidden = false;
          runBtn.disabled = false;
        } else if (data.status === "error") {
          clearInterval(pollTimer);
          progressLabel.textContent = `Error: ${data.error}`;
          runBtn.disabled = false;
        }
      } catch (err) {
        clearInterval(pollTimer);
        progressLabel.textContent = `Error: ${err.message}`;
        runBtn.disabled = false;
      }
    }, 1000);
  }

  // ------------------------------------------------------------------
  // Webcam workflow
  // ------------------------------------------------------------------
  const webcamImg = document.getElementById("webcam-img");
  const webcamOffline = document.getElementById("webcam-offline");
  const webcamStartBtn = document.getElementById("webcam-start-btn");
  const webcamStopBtn = document.getElementById("webcam-stop-btn");

  function startWebcam() {
    webcamImg.src = `/video_feed?ts=${Date.now()}`;
    webcamOffline.style.display = "none";
    webcamStartBtn.disabled = true;
    webcamStopBtn.disabled = false;
  }

  function stopWebcam() {
    webcamImg.removeAttribute("src");
    webcamOffline.style.display = "flex";
    webcamStartBtn.disabled = false;
    webcamStopBtn.disabled = true;
  }

  webcamImg.addEventListener("error", () => {
    webcamOffline.style.display = "flex";
  });

  webcamStartBtn.addEventListener("click", startWebcam);
  webcamStopBtn.addEventListener("click", stopWebcam);

  // Initial state: check whether a camera is even reachable server-side
  fetch("/webcam_status")
    .then((r) => r.json())
    .then((data) => {
      if (!data.available) {
        webcamStartBtn.disabled = true;
        webcamOffline.querySelector("p").textContent =
          "No camera detected on the server.";
      }
    })
    .catch(() => {});
})();
