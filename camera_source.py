"""Pick which camera to open.

A USB camera that briefly disconnects comes back under a new /dev/videoN
number when the old one is still held open, so a hard-coded index 0 breaks.
/dev/v4l/by-id/ has stable names per USB camera, so prefer those.
"""

import glob
import os


def camera_source():
    """Return the device to pass to cv2.VideoCapture: a path or an int index.

    Priority: CAMERA env var (index or path) -> first USB camera in
    /dev/v4l/by-id -> index 0 (non-Linux / no udev).
    """
    override = os.environ.get("CAMERA") or os.environ.get("CAMERA_INDEX")
    if override:
        return int(override) if override.isdigit() else override
    by_id = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
    for link in by_id:
        dev = os.path.basename(os.path.realpath(link))  # e.g. "video1"
        if dev.startswith("video") and dev[5:].isdigit():
            return int(dev[5:])  # int index -> OpenCV uses the V4L2 backend
    return 0
