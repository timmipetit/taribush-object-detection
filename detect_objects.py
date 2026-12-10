"""Standalone detector (debugging / running without the web UI).

Normally app.py runs detection itself, in a thread that shares the camera with
the web UI. Don't run this while app.py is running: only one process can open
the camera.
"""

import sys
import time

import cv2

from camera_source import camera_source
from detector import Detector, Game, ModelNotFound, ts

REOPEN_AFTER_FAILS = 20  # consecutive failed reads (~1s) before reopening


def open_camera():
    """Open the camera, retrying until it is there (e.g. after a USB hiccup)."""
    while True:
        src = camera_source()
        cap = cv2.VideoCapture(src)
        if cap.isOpened():
            print(f"[{ts()}] Camera opened: {src}")
            return cap
        cap.release()
        print(f"[{ts()}] Camera {src} not available, retrying in 2s")
        time.sleep(2)


def main() -> int:
    try:
        detector = Detector()
    except ModelNotFound as e:
        print(e)
        return 1
    game = Game(detector.scenes)
    cap = open_camera()
    fails = 0
    print("Looking...")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                fails += 1
                if fails >= REOPEN_AFTER_FAILS:
                    print(f"[{ts()}] Camera stopped delivering frames, reopening")
                    cap.release()
                    cap = open_camera()
                    fails = 0
                else:
                    time.sleep(0.05)
                game.step(None, 0)
                continue
            fails = 0
            game.step(*detector.classify(frame))
    except KeyboardInterrupt:
        pass
    finally:
        game.stop()
        cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
