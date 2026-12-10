const $ = (id) => document.getElementById(id);

const stream = $("stream");
const streamPlaceholder = $("stream-placeholder");
const labelSelect = $("label-select");
const labelInput = $("label-input");
const btnCapture = $("btn-capture");
const btnCameraToggle = $("btn-camera-toggle");
const btnDetStart = $("btn-detection-start");
const btnDetStop = $("btn-detection-stop");
const btnTrain = $("btn-train");
const btnExport = $("btn-export");
const btnImport = $("btn-import");
const importFile = $("import-file");
const importStatus = $("import-status");
const audioList = $("audio-list");
const detState = $("detection-state");
const detLog = $("detection-log");
const trainState = $("train-state");
const trainLog = $("train-log");
const sampleCounts = $("sample-counts");
const modeHint = $("mode-hint");
const gallery = $("sample-gallery");
const galleryTitle = $("gallery-title");
const galleryGrid = $("gallery-grid");
const datasetActions = $("dataset-actions");
$("gallery-close").onclick = () => closeGallery();
$("gallery-delete-label").onclick = async () => {
  const label = galleryLabel;
  if (!label) return;
  const n = galleryItems.length;
  if (!confirm(`Delete label "${label}" and all ${n} photo${n === 1 ? "" : "s"}? This cannot be undone.`)) return;
  try {
    await jsonFetch(`/api/samples/${encodeURIComponent(label)}`, { method: "DELETE" });
  } catch (e) {
    alert("Delete failed: " + e.message);
    return;
  }
  closeGallery();
};

let cameraOpen = false;
let detectionRunning = false;
let trainingRunning = false;

async function jsonFetch(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  let body = null;
  try { body = await res.json(); } catch { /* ignore */ }
  if (!res.ok) throw new Error((body && body.error) || `HTTP ${res.status}`);
  return body;
}

function activeLabel() {
  const typed = labelInput.value.trim();
  if (typed) return typed;
  return labelSelect.value;
}

function showStream(on) {
  if (on) {
    stream.src = "/api/stream.mjpg?t=" + Date.now();
    stream.style.display = "block";
    streamPlaceholder.style.display = "none";
  } else {
    stream.removeAttribute("src");
    stream.style.display = "none";
    streamPlaceholder.style.display = "flex";
  }
}

async function refreshSamples() {
  const data = await jsonFetch("/api/samples");
  const labels = data.labels || {};
  const names = Object.keys(labels).sort();

  const current = labelSelect.value;
  labelSelect.innerHTML = '<option value="">(new label below)</option>';
  for (const name of names) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = `${name} (${labels[name]})`;
    labelSelect.appendChild(opt);
  }
  if (names.includes(current)) labelSelect.value = current;

  sampleCounts.innerHTML = "";
  if (names.length === 0) {
    sampleCounts.textContent = "No samples yet.";
    return;
  }
  for (const name of names) {
    const pill = document.createElement("span");
    pill.className = "label-pill" + (name === galleryLabel ? " active" : "");
    const open = document.createElement("button");
    open.className = "open";
    open.textContent = `${name}: ${labels[name]}`;
    open.title = "Show photos";
    open.onclick = () => (name === galleryLabel ? closeGallery() : openGallery(name));
    pill.appendChild(open);
    sampleCounts.appendChild(pill);
  }
}

// === Per-label photo gallery ===
let galleryLabel = null;

function closeGallery() {
  galleryLabel = null;
  galleryItems = [];
  gallery.hidden = true;
  datasetActions.hidden = false;
  galleryGrid.innerHTML = "";
  refreshSamples();
}

function setGalleryTitle(count) {
  galleryTitle.textContent = `${galleryLabel} — ${count} photo${count === 1 ? "" : "s"}`;
}

async function openGallery(label) {
  galleryLabel = label;
  gallery.hidden = false;
  datasetActions.hidden = true;  // export/import only with no label open
  galleryTitle.textContent = `${label} — loading…`;
  galleryGrid.innerHTML = "";
  refreshSamples();  // highlight the active pill
  let data;
  try {
    data = await jsonFetch(`/api/samples/${encodeURIComponent(label)}`);
  } catch (e) {
    galleryTitle.textContent = `${label} — error: ${e.message}`;
    return;
  }
  if (galleryLabel !== label) return;  // user switched label meanwhile
  setGalleryTitle(data.files.length);
  const base = `/api/samples/${encodeURIComponent(label)}/`;
  galleryItems = data.files.map((fname) => ({ fname, url: base + encodeURIComponent(fname) }));
  for (const item of galleryItems) {
    const tile = document.createElement("div");
    tile.className = "thumb";
    const img = document.createElement("img");
    img.loading = "lazy";
    img.src = item.url;
    img.alt = item.fname;
    img.title = item.fname;
    img.onclick = () => openPhoto(galleryItems.indexOf(item));
    const del = document.createElement("button");
    del.className = "thumb-del";
    del.textContent = "×";
    del.title = "Delete this photo";
    del.onclick = () => deletePhoto(item);
    tile.appendChild(img);
    tile.appendChild(del);
    item.tile = tile;
    galleryGrid.appendChild(tile);
  }
}

let galleryItems = [];

async function deletePhoto(item) {
  if (!confirm(`Delete ${item.fname} from "${galleryLabel}"?`)) return false;
  try {
    const r = await jsonFetch(item.url, { method: "DELETE" });
    item.tile.remove();
    galleryItems = galleryItems.filter((x) => x !== item);
    setGalleryTitle(r.count);
    refreshSamples();
    return true;
  } catch (e) {
    alert("Delete failed: " + e.message);
    return false;
  }
}

// === Photo viewer modal ===
const viewer = $("photo-viewer");
const viewerImg = $("viewer-img");
const viewerName = $("viewer-name");
let viewerIndex = -1;

function openPhoto(index) {
  if (index < 0 || index >= galleryItems.length) return;
  viewerIndex = index;
  const item = galleryItems[index];
  viewerImg.src = item.url;
  viewerImg.alt = item.fname;
  viewerName.textContent = `${galleryLabel} / ${item.fname}  (${index + 1} of ${galleryItems.length})`;
  $("viewer-prev").disabled = index === 0;
  $("viewer-next").disabled = index === galleryItems.length - 1;
  if (!viewer.open) viewer.showModal();
}

$("viewer-prev").onclick = () => openPhoto(viewerIndex - 1);
$("viewer-next").onclick = () => openPhoto(viewerIndex + 1);
$("viewer-close").onclick = () => viewer.close();
$("viewer-delete").onclick = async () => {
  const item = galleryItems[viewerIndex];
  if (!item || !(await deletePhoto(item))) return;
  if (galleryItems.length === 0) viewer.close();
  else openPhoto(Math.min(viewerIndex, galleryItems.length - 1));
};
// Click on the dark backdrop (outside the content box) closes the viewer.
viewer.addEventListener("click", (e) => { if (e.target === viewer) viewer.close(); });
viewer.addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft") { e.preventDefault(); openPhoto(viewerIndex - 1); }
  if (e.key === "ArrowRight") { e.preventDefault(); openPhoto(viewerIndex + 1); }
});

async function openCamera() {
  try {
    await jsonFetch("/api/camera/open", { method: "POST" });
    cameraOpen = true;
    showStream(true);
    btnCapture.disabled = false;
    btnCameraToggle.textContent = "Close camera";
    updateModeHint();
  } catch (e) {
    alert("Could not open camera: " + e.message);
  }
}

async function closeCamera() {
  try {
    await jsonFetch("/api/camera/close", { method: "POST" });
  } catch (e) { /* ignore */ }
  cameraOpen = false;
  showStream(false);
  btnCapture.disabled = true;
  btnCameraToggle.textContent = "Open camera";
  updateModeHint();
}

btnCameraToggle.onclick = () => (cameraOpen ? closeCamera() : openCamera());

async function capture() {
  const label = activeLabel();
  if (!label) {
    alert("Choose or type a label first.");
    return;
  }
  if (!cameraOpen) {
    alert("Open the camera first.");
    return;
  }
  try {
    await jsonFetch("/api/samples", {
      method: "POST",
      body: JSON.stringify({ label }),
    });
    refreshSamples();
  } catch (e) {
    alert("Capture failed: " + e.message);
  }
}

btnCapture.onclick = capture;
window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !btnCapture.disabled &&
      document.activeElement !== labelInput) {
    e.preventDefault();
    capture();
  }
});

btnDetStart.onclick = async () => {
  try {
    await jsonFetch("/api/detection/start", { method: "POST" });
  } catch (e) {
    alert("Could not start detection: " + e.message);
    return;
  }
  // Server closed the camera as part of starting detection.
  cameraOpen = false;
  showStream(false);
  btnCapture.disabled = true;
  btnCameraToggle.textContent = "Open camera";
  pollDetection();
};

btnDetStop.onclick = async () => {
  await jsonFetch("/api/detection/stop", { method: "POST" });
  pollDetection();
};

btnExport.onclick = () => {
  // Browser handles the download via Content-Disposition.
  window.location.href = "/api/export";
};

btnImport.onclick = () => importFile.click();

importFile.onchange = async () => {
  const file = importFile.files && importFile.files[0];
  if (!file) return;
  const replace = confirm(
    "Replace existing samples?\n\n" +
    "OK = REPLACE (deletes current samples first)\n" +
    "Cancel = MERGE (adds to existing)"
  );
  const mode = replace ? "replace" : "merge";
  importStatus.textContent = `Uploading ${file.name}...`;
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await fetch(`/api/import?mode=${mode}`, { method: "POST", body: form });
    const body = await res.json();
    if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
    importStatus.textContent =
      `Imported ${body.imported} samples (${mode}), skipped ${body.skipped}.`;
    refreshSamples();
  } catch (e) {
    importStatus.textContent = "Import failed: " + e.message;
  } finally {
    importFile.value = "";  // allow re-selecting the same file
  }
};

btnTrain.onclick = async () => {
  if (!confirm("Train a new model? This will stop detection and may take several minutes.")) return;
  try {
    await jsonFetch("/api/train", { method: "POST" });
  } catch (e) {
    alert("Could not start training: " + e.message);
    return;
  }
  cameraOpen = false;
  showStream(false);
  btnCapture.disabled = true;
  btnCameraToggle.textContent = "Open camera";
  pollTraining();
};

async function pollDetection() {
  try {
    const s = await jsonFetch("/api/detection/status");
    detectionRunning = !!s.running;
    detState.textContent = s.running ? `running (pid ${s.pid})` : "stopped";
    detState.className = s.running ? "running" : "stopped";
    btnDetStart.disabled = s.running || trainingRunning;
    btnDetStop.disabled = !s.running;
    btnCameraToggle.disabled = s.running;
    detLog.textContent = (s.tail || []).join("\n");
    detLog.scrollTop = detLog.scrollHeight;
    updateModeHint();
  } catch (e) {
    detState.textContent = "error: " + e.message;
  }
}

async function pollTraining() {
  try {
    const s = await jsonFetch("/api/train/status");
    trainingRunning = !!s.running;
    if (s.running) {
      trainState.textContent = `running (pid ${s.pid})`;
    } else if (s.returncode === 0) {
      trainState.textContent = "completed";
    } else if (s.returncode !== null && s.returncode !== undefined) {
      trainState.textContent = `failed (code ${s.returncode})`;
    } else {
      trainState.textContent = "idle";
    }
    btnTrain.disabled = s.running;
    trainLog.textContent = (s.tail || []).join("\n");
    trainLog.scrollTop = trainLog.scrollHeight;
    updateModeHint();
  } catch (e) {
    trainState.textContent = "error: " + e.message;
  }
}

async function pollCamera() {
  try {
    const s = await jsonFetch("/api/camera/status");
    if (s.open !== cameraOpen) {
      cameraOpen = s.open;
      if (s.open) {
        showStream(true);
        btnCapture.disabled = false;
        btnCameraToggle.textContent = "Close camera";
      } else {
        showStream(false);
        btnCapture.disabled = true;
        btnCameraToggle.textContent = "Open camera";
      }
      updateModeHint();
    }
  } catch { /* ignore */ }
}

function updateModeHint() {
  if (trainingRunning) {
    modeHint.textContent = "Training in progress. Capture and detection are blocked.";
  } else if (detectionRunning) {
    modeHint.textContent = "Detection has the camera. Stop it to capture new samples.";
  } else if (cameraOpen) {
    modeHint.textContent = "Capture mode active. Pick a label and hit space.";
  } else {
    modeHint.textContent = "Open the camera to capture samples, or start detection.";
  }
}

function fmtBytes(n) {
  if (n < 1024) return n + " B";
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
  return (n / 1024 / 1024).toFixed(1) + " MB";
}

async function uploadAudio(label, file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`/api/audio/${encodeURIComponent(label)}`, {
    method: "POST",
    body: form,
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
  return body;
}

let lastAudioJson = null;

async function refreshAudio(force = false) {
  try {
    const data = await jsonFetch("/api/audio");
    // Only rebuild when something changed: rebuilding replaces the <audio>
    // elements, which stops playback (and loading) every poll.
    const json = JSON.stringify(data);
    if (!force && json === lastAudioJson) return;
    lastAudioJson = json;
    audioList.innerHTML = "";
    if (!data.labels || data.labels.length === 0) {
      audioList.innerHTML = '<p class="hint">No labels yet. Capture some samples or add an MP3 below.</p>';
      return;
    }
    for (const row of data.labels) {
      const div = document.createElement("div");
      div.className = "audio-row";

      const left = document.createElement("div");
      left.className = "label-name";
      left.textContent = row.label;

      const middle = document.createElement("div");
      if (row.audio) {
        const meta = document.createElement("div");
        meta.className = "meta";
        meta.textContent = `${row.audio.filename} — ${fmtBytes(row.audio.size)}`;
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.preload = "none";
        audio.src = `/api/audio/${encodeURIComponent(row.label)}?t=${Date.now()}`;
        middle.appendChild(meta);
        middle.appendChild(audio);
      } else {
        const span = document.createElement("span");
        span.className = "no-audio";
        span.textContent = row.has_training
          ? "no MP3 yet — detector will detect but stay silent"
          : "no MP3";
        middle.appendChild(span);
      }

      const actions = document.createElement("div");
      actions.className = "actions";

      const replaceBtn = document.createElement("button");
      replaceBtn.className = "secondary";
      replaceBtn.textContent = row.audio ? "Replace" : "Upload";
      replaceBtn.onclick = () => {
        const picker = document.createElement("input");
        picker.type = "file";
        picker.accept = ".mp3,audio/mpeg";
        picker.onchange = async () => {
          const f = picker.files[0];
          if (!f) return;
          try {
            await uploadAudio(row.label, f);
            refreshAudio(true);
          } catch (e) {
            alert("Upload failed: " + e.message);
          }
        };
        picker.click();
      };
      actions.appendChild(replaceBtn);

      if (row.audio) {
        const dl = document.createElement("a");
        dl.href = `/api/audio/${encodeURIComponent(row.label)}?download=1`;
        dl.innerHTML = "<button class='secondary'>Download</button>";
        actions.appendChild(dl);

        const del = document.createElement("button");
        del.className = "danger";
        del.textContent = "Delete";
        del.onclick = async () => {
          if (!confirm(`Delete MP3 for "${row.label}"?`)) return;
          await jsonFetch(`/api/audio/${encodeURIComponent(row.label)}`, { method: "DELETE" });
          refreshAudio();
        };
        actions.appendChild(del);
      }

      div.appendChild(left);
      div.appendChild(middle);
      div.appendChild(actions);
      audioList.appendChild(div);
    }
  } catch (e) {
    audioList.textContent = "Error loading audio: " + e.message;
  }
}

refreshSamples();
refreshAudio();
pollCamera();
pollDetection();
pollTraining();
setInterval(() => {
  pollDetection();
  pollTraining();  // always: another browser may have started training
}, 2000);
setInterval(refreshSamples, 5000);
setInterval(refreshAudio, 10000);
