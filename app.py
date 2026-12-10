"""Flask web app: capture training samples, manage detection, trigger training.

The webcam is owned by THIS process (cv2.VideoCapture). A background thread
keeps the latest JPEG frame, which is served as an MJPEG stream to the browser
and also used by the sample-capture endpoint. Because /dev/video0 can only be
held by one process, the Flask app must release the camera before
detect_objects.py starts, and reclaim it afterwards if the user wants to
capture again.
"""

import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import zipfile
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from camera_source import camera_source

ROOT = Path(__file__).parent.resolve()
DATA_DIR = ROOT / "data"
TRAINING_DIR = DATA_DIR / "training"
OUTPUT_DIR = DATA_DIR / "usb"
# Logs and ephemeral status files go to $LOG_DIR if set (e.g. a tmpfs like
# /run/taribush) so the SD card isn't hammered with continuous writes.
LOG_DIR = Path(os.environ.get("LOG_DIR") or DATA_DIR)
DETECTION_LOG = LOG_DIR / "detection.log"
TRAINING_LOG = LOG_DIR / "training.log"
TRAIN_STATUS = LOG_DIR / ".train.status.json"

LABEL_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,40}$")

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB cap for uploads


class Camera:
    """Owns the webcam handle. Background thread keeps the latest JPEG frame."""

    def __init__(self):
        self.index: int | str | None = None
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._last_jpeg: bytes | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._error: str | None = None

    def is_open(self) -> bool:
        with self._lock:
            return self._cap is not None

    def status(self) -> dict:
        with self._lock:
            return {
                "open": self._cap is not None,
                "has_frame": self._last_jpeg is not None,
                "error": self._error,
                "index": self.index,
            }

    def open(self) -> None:
        with self._lock:
            if self._cap is not None:
                return
            self.index = camera_source()
            cap = cv2.VideoCapture(self.index)
            if not cap.isOpened():
                cap.release()
                self._error = f"could not open camera {self.index}"
                raise RuntimeError(self._error)
            self._cap = cap
            self._error = None
            self._last_jpeg = None
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def close(self) -> None:
        with self._lock:
            self._stop.set()
            thread = self._thread
            self._thread = None
        if thread:
            thread.join(timeout=2)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._last_jpeg = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                cap = self._cap
            if cap is None:
                return
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                with self._lock:
                    self._last_jpeg = buf.tobytes()

    def get_jpeg(self) -> bytes | None:
        with self._lock:
            return self._last_jpeg


class ProcessManager:
    """Owns at most one long-running child process (detection or training)."""

    def __init__(self, name: str, log_path: Path):
        self.name = name
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.tail: deque[str] = deque(maxlen=200)
        self._lock = threading.Lock()
        self._reader: threading.Thread | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self.proc is not None and self.proc.poll() is None

    def start(self, argv: list[str], cwd: Path) -> dict:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": False, "error": f"{self.name} already running", "pid": self.proc.pid}
            self.tail.clear()
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = self.log_path.open("w")
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            self.proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
                # Own process group, so stop() also kills grandchildren
                # (e.g. the looping mpv started by detect_objects.py).
                start_new_session=True,
            )
            pid = self.proc.pid
            proc_ref = self.proc
        self._reader = threading.Thread(
            target=self._pump, args=(proc_ref, log_fh), daemon=True
        )
        self._reader.start()
        return {"ok": True, "pid": pid}

    def _pump(self, proc: subprocess.Popen, log_fh) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self.tail.append(line.rstrip("\n"))
                log_fh.write(line)
                log_fh.flush()
        finally:
            log_fh.close()

    def stop(self, timeout: float = 5.0) -> dict:
        with self._lock:
            proc = self.proc
        if proc is None or proc.poll() is not None:
            return {"ok": True, "note": "not running"}
        self._signal_group(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._signal_group(proc, signal.SIGKILL)
            proc.wait(timeout=2)
        # Anything left in the group (e.g. mpv) once the parent is gone.
        self._signal_group(proc, signal.SIGKILL)
        return {"ok": True}

    @staticmethod
    def _signal_group(proc: subprocess.Popen, sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def status(self) -> dict:
        with self._lock:
            running = self.proc is not None and self.proc.poll() is None
            pid = self.proc.pid if self.proc else None
            returncode = self.proc.returncode if self.proc and not running else None
        return {
            "running": running,
            "pid": pid,
            "returncode": returncode,
            "tail": list(self.tail)[-30:],
        }


camera = Camera()
detection = ProcessManager("detection", DETECTION_LOG)
training = ProcessManager("training", TRAINING_LOG)


def _ensure_dirs() -> None:
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def _label_dirs() -> list[Path]:
    if not TRAINING_DIR.exists():
        return []
    return [d for d in TRAINING_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")]


# === Routes ===

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/static/<path:path>")
def static_files(path):
    return send_from_directory(app.static_folder, path)


@app.route("/api/camera/status", methods=["GET"])
def camera_status():
    return jsonify(camera.status())


@app.route("/api/camera/open", methods=["POST"])
def camera_open():
    if detection.is_running():
        return jsonify({"ok": False, "error": "detection is running — stop it first"}), 409
    try:
        camera.open()
    except RuntimeError as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    return jsonify({"ok": True, **camera.status()})


@app.route("/api/camera/close", methods=["POST"])
def camera_close():
    camera.close()
    return jsonify({"ok": True})


@app.route("/api/stream.mjpg")
def stream():
    boundary = b"--frame"

    def gen():
        while camera.is_open():
            jpeg = camera.get_jpeg()
            if jpeg is None:
                time.sleep(0.05)
                continue
            yield boundary + b"\r\nContent-Type: image/jpeg\r\nContent-Length: " \
                + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(0.05)  # ~20 fps to client

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/samples", methods=["GET"])
def list_samples():
    counts = {d.name: sum(1 for _ in d.glob("*.jpg")) for d in _label_dirs()}
    return jsonify({"labels": counts})


@app.route("/api/samples", methods=["POST"])
def create_sample():
    body = request.get_json(silent=True) or {}
    label = (body.get("label") or "").strip()
    if not LABEL_RE.match(label):
        return jsonify({"error": "label must be 1-40 chars, letters/digits/_/- only"}), 400
    if not camera.is_open():
        return jsonify({"error": "camera is not open"}), 409
    image_bytes = camera.get_jpeg()
    if not image_bytes:
        return jsonify({"error": "no frame available yet"}), 503

    _ensure_dirs()
    label_dir = TRAINING_DIR / label
    label_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{int(time.time() * 1000)}.jpg"
    (label_dir / fname).write_bytes(image_bytes)
    count = sum(1 for _ in label_dir.glob("*.jpg"))
    return jsonify({"ok": True, "label": label, "filename": fname, "count": count})


SAMPLE_RE = re.compile(r"^[a-zA-Z0-9_\-][a-zA-Z0-9_\-.]{0,100}\.jpg$")


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


@app.route("/api/samples/<label>", methods=["POST"])
def create_label(label):
    if not LABEL_RE.match(label):
        return jsonify({"error": "label must be 1-40 chars, letters/digits/_/- only"}), 400
    label_dir = TRAINING_DIR / label
    existed = label_dir.is_dir()
    label_dir.mkdir(parents=True, exist_ok=True)
    return jsonify({"ok": True, "label": label, "existed": existed})


@app.route("/api/samples/<label>", methods=["GET"])
def list_label_samples(label):
    if not LABEL_RE.match(label):
        return jsonify({"error": "invalid label"}), 400
    label_dir = TRAINING_DIR / label
    if not label_dir.is_dir():
        return jsonify({"error": "unknown label"}), 404
    files = sorted(
        (f.name for f in label_dir.glob("*.jpg") if SAMPLE_RE.match(f.name)),
        key=_natural_key,
        reverse=True,  # newest captures (largest timestamps) first
    )
    return jsonify({"label": label, "files": files})


@app.route("/api/samples/<label>/<fname>", methods=["GET"])
def get_sample(label, fname):
    if not LABEL_RE.match(label) or not SAMPLE_RE.match(fname):
        return jsonify({"error": "invalid name"}), 400
    # Sample files never change once written, so let the browser cache them.
    return send_from_directory(TRAINING_DIR / label, fname, mimetype="image/jpeg", max_age=86400)


@app.route("/api/samples/<label>/<fname>", methods=["DELETE"])
def delete_sample(label, fname):
    if not LABEL_RE.match(label) or not SAMPLE_RE.match(fname):
        return jsonify({"error": "invalid name"}), 400
    path = TRAINING_DIR / label / fname
    if not path.is_file():
        return jsonify({"error": "not found"}), 404
    path.unlink()
    count = sum(1 for _ in (TRAINING_DIR / label).glob("*.jpg"))
    return jsonify({"ok": True, "count": count})


@app.route("/api/samples/<label>", methods=["DELETE"])
def delete_label(label):
    if not LABEL_RE.match(label):
        return jsonify({"error": "invalid label"}), 400
    label_dir = TRAINING_DIR / label
    if not label_dir.exists():
        return jsonify({"ok": True, "note": "did not exist"})
    removed = 0
    for f in label_dir.glob("*.jpg"):
        f.unlink()
        removed += 1
    try:
        label_dir.rmdir()
    except OSError:
        pass
    return jsonify({"ok": True, "removed": removed})


@app.route("/api/export", methods=["GET"])
def export_samples():
    if not _label_dirs():
        return jsonify({"error": "no training samples yet"}), 400
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for label_dir in _label_dirs():
            for jpg in sorted(label_dir.glob("*.jpg")):
                arcname = f"{label_dir.name}/{jpg.name}"
                zf.write(jpg, arcname)
    buf.seek(0)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Response(
        buf.getvalue(),
        mimetype="application/zip",
        headers={"Content-Disposition": f'attachment; filename="training-{stamp}.zip"'},
    )


@app.route("/api/import", methods=["POST"])
def import_samples():
    mode = request.args.get("mode", "merge")  # "merge" (default) or "replace"
    upload = request.files.get("file")
    if upload is None:
        return jsonify({"error": "missing 'file' field (multipart upload)"}), 400

    try:
        zf = zipfile.ZipFile(upload.stream)
    except zipfile.BadZipFile:
        return jsonify({"error": "not a valid zip file"}), 400

    _ensure_dirs()
    if mode == "replace":
        for d in _label_dirs():
            for f in d.glob("*.jpg"):
                f.unlink()
            try: d.rmdir()
            except OSError: pass

    imported = 0
    skipped = 0
    per_label: dict[str, int] = {}
    seen_labels: set[str] = set()
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename.replace("\\", "/").lstrip("/")
        # Reject anything with .. or absolute paths
        if ".." in name.split("/") or name.startswith("/"):
            skipped += 1
            continue
        parts = name.split("/")
        if len(parts) != 2:
            skipped += 1
            continue
        label, fname = parts
        if not LABEL_RE.match(label) or not fname.lower().endswith(".jpg"):
            skipped += 1
            continue
        # Safety cap on per-file size (50 MB)
        if info.file_size > 50 * 1024 * 1024:
            skipped += 1
            continue
        target_dir = TRAINING_DIR / label
        target_dir.mkdir(parents=True, exist_ok=True)
        # Avoid collisions by prefixing on conflict
        target = target_dir / fname
        if target.exists():
            target = target_dir / f"{int(time.time() * 1000)}-{fname}"
        with zf.open(info) as src, target.open("wb") as dst:
            dst.write(src.read())
        imported += 1
        per_label[label] = per_label.get(label, 0) + 1
        seen_labels.add(label)

    return jsonify({
        "ok": True,
        "mode": mode,
        "imported": imported,
        "skipped": skipped,
        "labels": sorted(seen_labels),
        "per_label": per_label,
    })


def _audio_files() -> dict[str, dict]:
    result: dict[str, dict] = {}
    if OUTPUT_DIR.exists():
        for f in sorted(OUTPUT_DIR.glob("*.mp3")):
            result[f.stem] = {"filename": f.name, "size": f.stat().st_size}
    return result


@app.route("/api/audio", methods=["GET"])
def list_audio():
    audio = _audio_files()
    training_labels = sorted(d.name for d in _label_dirs())
    names = sorted(set(training_labels) | set(audio.keys()))
    return jsonify({
        "labels": [
            {
                "label": name,
                "has_training": name in training_labels,
                "audio": audio.get(name),
            }
            for name in names
        ]
    })


@app.route("/api/audio/<label>", methods=["GET"])
def get_audio(label):
    if not LABEL_RE.match(label):
        return jsonify({"error": "invalid label"}), 400
    path = OUTPUT_DIR / f"{label}.mp3"
    if not path.is_file():
        return jsonify({"error": "not found"}), 404
    as_attachment = request.args.get("download") == "1"
    return send_from_directory(
        OUTPUT_DIR, f"{label}.mp3",
        mimetype="audio/mpeg",
        as_attachment=as_attachment,
    )


@app.route("/api/audio/<label>", methods=["POST"])
def upload_audio(label):
    if not LABEL_RE.match(label):
        return jsonify({"error": "invalid label"}), 400
    upload = request.files.get("file")
    if upload is None:
        return jsonify({"error": "missing 'file' field (multipart upload)"}), 400
    filename = (upload.filename or "").lower()
    if not filename.endswith(".mp3"):
        return jsonify({"error": "file must be .mp3"}), 400
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_DIR / f"{label}.mp3"
    upload.save(target)
    return jsonify({"ok": True, "label": label, "size": target.stat().st_size})


@app.route("/api/audio/<label>", methods=["DELETE"])
def delete_audio(label):
    if not LABEL_RE.match(label):
        return jsonify({"error": "invalid label"}), 400
    path = OUTPUT_DIR / f"{label}.mp3"
    if path.exists():
        path.unlink()
        return jsonify({"ok": True, "deleted": True})
    return jsonify({"ok": True, "deleted": False})


@app.route("/api/detection/status", methods=["GET"])
def detection_status():
    return jsonify(detection.status())


@app.route("/api/detection/start", methods=["POST"])
def detection_start():
    if training.is_running():
        return jsonify({"ok": False, "error": "training is running"}), 409
    camera.close()  # release the camera so the child can grab it
    result = detection.start([sys.executable, "detect_objects.py"], cwd=ROOT)
    return jsonify(result), (200 if result.get("ok") else 409)


@app.route("/api/detection/stop", methods=["POST"])
def detection_stop():
    return jsonify(detection.stop())


@app.route("/api/train", methods=["POST"])
def train_start():
    if training.is_running():
        return jsonify({"ok": False, "error": "training already running"}), 409
    detection.stop()
    camera.close()  # free RAM; not strictly required for the camera

    if not _label_dirs():
        return jsonify({"ok": False, "error": "no training samples yet"}), 400

    _ensure_dirs()
    TRAIN_STATUS.write_text(json.dumps({
        "started": time.time(), "state": "running",
        "step": "Getting ready", "message": "Starting up…", "progress": 0.0,
    }))
    # No --log: ProcessManager already writes train.py's stdout to TRAINING_LOG.
    argv = [
        sys.executable, "train.py",
        "--input", str(TRAINING_DIR),
        "--output", str(OUTPUT_DIR),
        "--status", str(TRAIN_STATUS),
    ]
    result = training.start(argv, cwd=ROOT)
    return jsonify(result), (200 if result.get("ok") else 409)


@app.route("/api/train/status", methods=["GET"])
def train_status():
    st = training.status()
    # Plain-language progress written by train.py (only meaningful once a run
    # has been started by this app instance).
    st["progress"] = None
    if st["pid"] is not None:
        try:
            st["progress"] = json.loads(TRAIN_STATUS.read_text())
        except (OSError, ValueError):
            pass
    return jsonify(st)


def _cleanup(*_):
    detection.stop()
    training.stop()
    camera.close()
    sys.exit(0)


def _maybe_autostart_detection() -> None:
    """If AUTO_START_DETECTION=1, spawn detect_objects.py at boot (used by systemd)."""
    if os.environ.get("AUTO_START_DETECTION", "0") not in ("1", "true", "yes"):
        return
    result = detection.start([sys.executable, "detect_objects.py"], cwd=ROOT)
    if result.get("ok"):
        print(f"Auto-started detection (pid {result.get('pid')})", flush=True)
    else:
        print(f"Auto-start failed: {result.get('error')}", flush=True)


if __name__ == "__main__":
    _ensure_dirs()
    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)
    _maybe_autostart_detection()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    # threaded=True so the long-lived MJPEG stream doesn't block other requests.
    # debug=False so the reloader doesn't double-start child processes / cameras.
    app.run(host=host, port=port, debug=False, threaded=True)
