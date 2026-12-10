# taribush-object-detection

Scene-triggered audio for a Raspberry Pi. A TFLite classifier watches the webcam
and plays a matching MP3 when a configured scene is recognized. Models can be
trained either via Google Teachable Machine (legacy workflow) or via the
in-tree web UI + `train.py` (new workflow).

## Layout

- `detect_objects.py` — the long-running detector. Loads a `.tflite` model and
  `labels.txt` from `data/usb/` (written by training), falling back to a USB
  stick (`/media/...` on the Pi) and plays `<label>.mp3` when a label is seen for 3 seconds.
- `app.py` — Flask web UI (port 5000). Captures training samples from the
  browser, manages the detection subprocess, and triggers training.
- `train.py` — fine-tunes a Dense head on top of frozen MobileNetV2 features
  and exports `model.tflite` + `labels.txt` in Teachable Machine format.

## Install

### Fresh Raspberry Pi (assuming Raspberry Pi OS + `pi` user, uid 1000)

```sh
# 1. System packages: mpv plays the MP3s, git fetches the repo.
sudo apt update && sudo apt install -y mpv git

# 2. Install uv (the package/Python manager).
curl -LsSf https://astral.sh/uv/install.sh | sh
exec $SHELL -l   # pick up ~/.local/bin on PATH

# 3. Clone.
git clone https://github.com/timmipetit/taribush-object-detection.git  ~/taribush-object-detection
cd ~/taribush-object-detection

# 4. Install deps (downloads Python 3.11 + TensorFlow + everything else).
uv sync --extra web --extra train

# 5. Install + enable the systemd unit (auto-starts at boot).
sudo cp systemd/taribush.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now taribush.service

# 6. Watch it come up.
journalctl -u taribush.service -f
```

After step 5 the web UI is at `http://<pi>:5000` and `detect_objects.py` is
auto-started (looks at `data/usb/model.tflite`, falls back gracefully if the
model isn't there yet). Capture samples + train via the web UI and detection
picks up the new model on the next "Start detection" click.

**If your user is not `pi` or UID is not 1000**, edit
`systemd/taribush.service` first: change `User=`, the two `/home/pi/...`
paths, and `XDG_RUNTIME_DIR=/run/user/1000` to match.

### Other install variants

```sh
uv sync                       # inference only (smallest install)
uv sync --extra web           # + web UI
uv sync --extra web --extra train  # + TensorFlow for training
```

Run scripts with `uv run`, e.g. `uv run app.py` or `uv run detect_objects.py`.

## Usage

1. Start the web UI on the device with the webcam (Pi or dev laptop):
   `uv run app.py`. Open `http://<host>:5000` from any browser on the
   network — the webcam is read server-side, so the browser just displays an
   MJPEG stream.
2. Click **Open camera** in the Capture panel. The server grabs the device
   webcam via OpenCV and starts streaming frames.
3. Type a new label (e.g. `empty`, `person`) and capture ≥15 frames per class
   (space = capture). Repeat for each class.
4. Click **Train model**. The UI stops detection, runs `train.py`, and writes
   `data/usb/model.tflite` + `data/usb/labels.txt`. Use the **Audio** panel to
   upload matching `<label>.mp3` files.
5. Click **Start detection**.

`detect_objects.py` looks for a `.tflite` model in this order:

1. `$MODEL_DIR` — env var override (e.g. `MODEL_DIR=/some/path uv run detect_objects.py`).
2. The project's `data/usb/` directory — where the web UI writes trained models.
3. A USB stick under `/media/<user>/<stick>/` — fallback when there is no local model.

So once you've trained via the web UI, the model is used on the next detection
start, even with a USB stick still plugged in. To go back to the stick's model,
remove `data/usb/*.tflite`.

## Managing the systemd service

Once installed (see fresh-Pi steps above):

```sh
sudo systemctl restart taribush.service       # after a code change
sudo systemctl stop taribush.service          # disable temporarily
journalctl -u taribush.service -f             # live logs
```

To boot with the web UI ready but detection NOT running automatically, remove
the `Environment="AUTO_START_DETECTION=1"` line from
`/etc/systemd/system/taribush.service` and `sudo systemctl daemon-reload &&
sudo systemctl restart taribush.service`. Then start detection via the UI.

If an old `object-detection.service` is still present on a previous install,
disable it: `sudo systemctl disable --now object-detection.service` — both
units would fight over `/dev/video0`.

## Resilience (SD card + hangs)

The Pi is hard-power-cycled in normal use (escape-room switch). Two
mitigations are baked into the systemd unit and recommended config:

**1. Logs on tmpfs (no SD writes from runtime logs).** The unit sets
`RuntimeDirectory=taribush` (auto-created at `/run/taribush` as tmpfs) and
`Environment="LOG_DIR=/run/taribush"`. `detection.log`, `training.log`, and
`.train.status.json` go there instead of `data/`. Logs vanish on reboot —
that's fine, since `journalctl -u taribush.service` keeps the durable copy.

**2. System watchdog (auto-reboot on kernel/system hang).** On the Pi, edit
`/etc/systemd/system.conf.d/10-watchdog.conf` (create the dir if missing):

```ini
[Manager]
RuntimeWatchdogSec=15s
RebootWatchdogSec=2min
```

Then reload:

```sh
sudo mkdir -p /etc/systemd/system.conf.d
sudo nano /etc/systemd/system.conf.d/10-watchdog.conf   # paste the snippet
sudo systemctl daemon-reexec
wdctl                                                   # confirm watchdog is armed
```

If the kernel or PID 1 stops responding, the BCM2835 hardware watchdog will
reboot the Pi within 15s. The Pi 5 enables `bcm2835_wdt` by default; if
`wdctl` says "No watchdog device available", add `dtparam=watchdog=on` to
`/boot/firmware/config.txt` and reboot.

This does NOT catch a hung Flask app — it catches kernel hangs. For app-level
hangs, `Restart=on-failure` in the unit handles crashes; if the app gets
wedged but doesn't crash, the only signal is the unreachable web UI.

## Why the web UI manages the detection process

The device's webcam can only be held by one process at a time. Both `app.py`
(for the capture stream) and `detect_objects.py` (for inference) want to open
`/dev/video0` via OpenCV. To avoid contention, `app.py` owns
`detect_objects.py` as a subprocess and releases its own camera handle before
starting the child. Training also stops detection first to free RAM.

The browser just renders the MJPEG stream that `app.py` serves at `/api/stream.mjpg`.
The camera is found automatically via `/dev/v4l/by-id/` (so it survives a USB
reconnect that renumbers it); set `CAMERA=<index or path>` to override.

## Data layout

```
data/
├── training/
│   ├── empty/      # browser-captured JPEGs
│   └── person/
├── usb/            # training output — detector loads from here first,
│   ├── model.tflite #   USB stick is the fallback (override with $MODEL_DIR)
│   ├── labels.txt
│   └── *.mp3
├── detection.log
└── training.log
```

`data/training/`, generated models, and logs are gitignored.
