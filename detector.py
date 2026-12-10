"""Model + game logic, shared by app.py (detection thread) and detect_objects.py.

- find_usb_content(): where the model/labels/mp3s live
- Detector: loads the .tflite model and classifies a BGR frame
- Game: the "scene seen for 3 s -> loop its mp3, lost for 3 s -> stop" logic
"""

import os
import subprocess
import time
from datetime import datetime

import cv2
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter as TfliteInterpreter
except ImportError:  # e.g. macOS dev machine: ai-edge-litert only ships Linux wheels
    try:
        import tensorflow as tf
        TfliteInterpreter = tf.lite.Interpreter
    except ImportError:
        TfliteInterpreter = None

USB_MOUNT_BASE = "/media"  # Raspberry Pi OS mounts USB sticks here
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_FALLBACK_DIR = os.path.join(SCRIPT_DIR, "data", "usb")
CONFIDENCE_THRESHOLD = 0.5
DETECTION_TIME_THRESHOLD = 3   # Seconds of detection before playing
LOSS_TIME_THRESHOLD = 3        # Seconds of no detection before stopping


def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _tflite_in(directory):
    """Return (directory, model_path) if directory holds a .tflite, else (None, None)."""
    try:
        entries = os.listdir(directory)
    except OSError:
        return (None, None)
    for f in entries:
        if f.endswith(".tflite") and not f.startswith("._"):  # skip macOS AppleDouble junk
            return (directory, os.path.join(directory, f))
    return (None, None)


def find_usb_content(log=print):
    """Find a .tflite model. Priority: MODEL_DIR env var -> local data/usb/ (what the
    web UI trains into) -> USB stick under /media (fallback).
    Returns (content_dir, model_path) or (None, None)."""
    override = os.environ.get("MODEL_DIR")
    if override:
        found = _tflite_in(override)
        if found[0]:
            log(f"Using MODEL_DIR override: {override}")
            return found
        log(f"MODEL_DIR={override} set but no .tflite there; trying local / USB fallback")

    found = _tflite_in(LOCAL_FALLBACK_DIR)
    if found[0]:
        log(f"Using local model: {LOCAL_FALLBACK_DIR}")
        return found

    if os.path.isdir(USB_MOUNT_BASE):
        for user_dir in os.listdir(USB_MOUNT_BASE):
            user_path = os.path.join(USB_MOUNT_BASE, user_dir)
            if not os.path.isdir(user_path):
                continue
            for stick in os.listdir(user_path):
                stick_path = os.path.join(user_path, stick)
                if not os.path.isdir(stick_path):
                    continue
                found = _tflite_in(stick_path)
                if found[0]:
                    log(f"No local model; using USB stick: {stick_path}")
                    return found

    return (None, None)


class ModelNotFound(Exception):
    pass


class Detector:
    """Loads the model + labels + mp3 mapping and classifies frames."""

    def __init__(self, log=print):
        if TfliteInterpreter is None:
            raise ModelNotFound("No TFLite runtime installed (ai-edge-litert or tensorflow)")
        log("Looking for a .tflite model (MODEL_DIR, data/usb/, USB stick)...")
        content_dir, model_path = find_usb_content(log)
        if not content_dir:
            raise ModelNotFound(
                "No .tflite model found (looked in MODEL_DIR, "
                f"{LOCAL_FALLBACK_DIR}/ and USB sticks under {USB_MOUNT_BASE}/)")
        log(f"Using model: {model_path}")
        self.content_dir = content_dir
        self.model_path = model_path
        self.model_mtime = os.path.getmtime(model_path)  # i.e. when it was trained/copied

        with open(os.path.join(content_dir, "labels.txt")) as f:
            # Teachable Machine format: "0 scene1", "1 scene2", etc.
            self.labels = [line.strip().split(maxsplit=1)[-1] for line in f if line.strip()]

        self.scenes: dict[str, str] = {}
        for label in self.labels:
            audio_file = os.path.join(content_dir, f"{label}.mp3")
            if os.path.isfile(audio_file):
                self.scenes[label] = audio_file
            else:
                log(f"  No {label}.mp3 found, {label} will be silent")
        log(f"Loaded {len(self.scenes)} scene(s) with audio: {', '.join(self.scenes)}")

        self.interpreter = TfliteInterpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.height = self.input_details[0]["shape"][1]
        self.width = self.input_details[0]["shape"][2]

    def classify(self, frame_bgr) -> tuple[str, float]:
        """Classify a BGR frame. Returns (label, confidence)."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # Center crop to square before resizing to avoid squishing
        h, w, _ = frame_rgb.shape
        size = min(h, w)
        y0, x0 = (h - size) // 2, (w - size) // 2
        img = cv2.resize(frame_rgb[y0:y0 + size, x0:x0 + size], (self.width, self.height))
        input_data = np.expand_dims(img, axis=0)

        input_type = self.input_details[0]["dtype"]
        if input_type == np.float32:
            # Teachable Machine (MobileNet) expects -1.0 to 1.0
            input_data = (input_data.astype(np.float32) / 127.5) - 1.0
        else:
            input_data = input_data.astype(np.uint8)

        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.output_details[0]["index"])[0]

        top = int(np.argmax(out))
        if input_type == np.uint8 or out[top] > 1.0:
            confidence = out[top] / 255.0
        else:
            confidence = float(out[top])
        return (self.labels[top], confidence)


def play_audio(audio_path):
    return subprocess.Popen([
        "mpv", audio_path,
        "--loop",            # Loop forever
        "--no-video",        # Audio only
        "--really-quiet",    # Suppress logs
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_audio(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()


class Game:
    """Plays a scene's mp3 once it's been seen for a while; stops when it's gone."""

    def __init__(self, scenes: dict[str, str], log=print, on_event=None):
        self.scenes = scenes
        self.log = log
        self.on_event = on_event or (lambda text: None)  # plain-language events for the UI
        self.detection_start = None   # (scene_name, timestamp) for the scene we're tracking
        self.last_active = time.time()  # last time any known scene was detected
        self.audio_proc = None
        self.current_scene = None

    def step(self, detected: str | None, confidence: float, now: float | None = None) -> None:
        now = time.time() if now is None else now
        if detected and confidence > CONFIDENCE_THRESHOLD:
            # Track which specific scene we're seeing consistently
            if self.detection_start is None or self.detection_start[0] != detected:
                self.detection_start = (detected, now)
            self.last_active = now
        else:
            self.detection_start = None

        # Switch to new scene if detected consistently for long enough
        if self.detection_start:
            scene, start_time = self.detection_start
            if scene != self.current_scene and now - start_time >= DETECTION_TIME_THRESHOLD:
                stop_audio(self.audio_proc)
                self.audio_proc = None
                if scene in self.scenes:
                    self.log(f"[{ts()}] Detected {scene} for {DETECTION_TIME_THRESHOLD}s, playing {self.scenes[scene]}")
                    try:
                        self.audio_proc = play_audio(self.scenes[scene])
                        self.on_event(f'Sees "{scene}", playing its sound')
                    except OSError as e:  # e.g. mpv not installed: keep detecting, just silently
                        self.log(f"[{ts()}] Could not play audio: {e}")
                        self.on_event(f'Sees "{scene}", but its sound could not be played')
                else:
                    self.log(f"[{ts()}] Detected {scene} for {DETECTION_TIME_THRESHOLD}s (no audio)")
                    self.on_event(f'Sees "{scene}" (no sound for this label)')
                self.current_scene = scene

        # Stop audio if no known scene detected for LOSS_TIME_THRESHOLD
        if self.current_scene and now - self.last_active > LOSS_TIME_THRESHOLD:
            self.log(f"[{ts()}] Lost sight of {self.current_scene} for {LOSS_TIME_THRESHOLD}s, stopping audio")
            self.on_event(f'"{self.current_scene}" out of view, sound stopped')
            self.stop()

    def stop(self) -> None:
        stop_audio(self.audio_proc)
        self.audio_proc = None
        self.current_scene = None
        self.detection_start = None
