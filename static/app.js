const $ = (id) => document.getElementById(id);

const stream = $("stream");
const streamPlaceholder = $("stream-placeholder");
const btnCapture = $("btn-capture");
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

const LABEL_RE = /^[a-zA-Z0-9_\-]{1,40}$/;
const captureTarget = $("capture-target");

// Capture always goes into the label whose photos are open below the preview.
function updateCaptureButton() {
  btnCapture.disabled = !cameraOpen || !galleryLabel;
  btnCapture.textContent = galleryLabel ? `Capture into "${galleryLabel}" (or press the space button)` : "Capture (or press the space button)";
  captureTarget.textContent = galleryLabel
    ? ""
    : "Pick a label on the right (or create one) to capture into it.";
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

  const np = $("new-photos");
  const n = data.new_since_model;
  np.hidden = !n;
  if (n) {
    np.textContent = `${n} new photo${n === 1 ? "" : "s"} since the last training` +
      (data.model_time ? ` (${fmtModelTime(data.model_time)})` : "") +
      ". Train again to use them in the game.";
  }

  sampleCounts.innerHTML = "";
  if (names.length === 0) {
    sampleCounts.innerHTML = '<p class="hint">No labels yet.</p>';
    return;
  }
  for (const name of names) {
    const row = document.createElement("button");
    row.className = "label-item" + (name === galleryLabel ? " active" : "");
    row.title = name === galleryLabel ? "Close photos" : "Show photos";
    const n = document.createElement("span");
    n.className = "name";
    n.textContent = name;
    const c = document.createElement("span");
    c.className = "count";
    c.textContent = labels[name];
    row.append(n, c);
    row.onclick = () => (name === galleryLabel ? closeGallery() : openGallery(name));
    sampleCounts.appendChild(row);
  }
}

// === Create a new label ===
const btnNewLabel = $("btn-new-label");
const newLabelForm = $("new-label-form");
const newLabelInput = $("new-label-input");

function showNewLabelForm(show) {
  btnNewLabel.hidden = show;
  newLabelForm.hidden = !show;
  if (show) { newLabelInput.value = ""; newLabelInput.focus(); }
}
btnNewLabel.onclick = () => showNewLabelForm(true);
$("new-label-cancel").onclick = () => showNewLabelForm(false);
newLabelInput.addEventListener("keydown", (e) => { if (e.key === "Escape") showNewLabelForm(false); });
newLabelForm.onsubmit = async (e) => {
  e.preventDefault();
  const label = newLabelInput.value.trim();
  if (!LABEL_RE.test(label)) {
    alert("Label must be 1-40 characters: letters, digits, _ or -");
    return;
  }
  try {
    await jsonFetch(`/api/samples/${encodeURIComponent(label)}`, { method: "POST" });
  } catch (err) {
    alert("Could not create label: " + err.message);
    return;
  }
  showNewLabelForm(false);
  openGallery(label);
};

// === Per-label photo gallery ===
let galleryLabel = null;

function closeGallery() {
  galleryLabel = null;
  galleryItems = [];
  gallery.hidden = true;
  datasetActions.hidden = false;
  updateCaptureButton();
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
  updateCaptureButton();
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
  for (const item of galleryItems) galleryGrid.appendChild(makeTile(item));
}

function makeTile(item) {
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
  return tile;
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

async function capture() {
  const label = galleryLabel;
  if (!label || !cameraOpen) return;
  try {
    const r = await jsonFetch("/api/samples", {
      method: "POST",
      body: JSON.stringify({ label }),
    });
    if (galleryLabel === label) {
      // Newest first: show the new photo at the front of the list.
      const item = { fname: r.filename, url: `/api/samples/${encodeURIComponent(label)}/${encodeURIComponent(r.filename)}` };
      galleryItems.unshift(item);
      const tile = makeTile(item);
      galleryGrid.querySelectorAll(".just-added").forEach((t) => t.classList.remove("just-added"));
      tile.classList.add("just-added");
      galleryGrid.prepend(tile);
      galleryGrid.scrollTop = 0;
      setGalleryTitle(r.count);
    }
    refreshSamples();
  } catch (e) {
    alert("Capture failed: " + e.message);
  }
}

btnCapture.onclick = capture;
window.addEventListener("keydown", (e) => {
  const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
  if (e.code === "Space" && !btnCapture.disabled && !typing && !viewer.open) {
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
  if (!confirm("Train a new model? Detection pauses during training (10–20 minutes) and restarts with the new model.")) return;
  try {
    await jsonFetch("/api/train", { method: "POST" });
  } catch (e) {
    alert("Could not start training: " + e.message);
    return;
  }
  pollTraining();
};

async function pollDetection() {
  try {
    const s = await jsonFetch("/api/detection/status");
    detectionRunning = !!s.running;
    const state = s.state || (s.running ? "running" : "stopped");
    detState.textContent = {
      running: "The game is running",
      waiting_camera: "Waiting for the camera…",
      stopped: "The game is stopped",
      no_model: "No model yet: take photos and train first",
      error: "Something went wrong",
    }[state] || state;
    $("det-dot").className = "dot " + state;
    const now = $("det-now");
    now.textContent = state === "waiting_camera" ? "Check that the camera is plugged in. It starts by itself once connected."
      : state === "error" ? "Try Start detection again; details are in the technical log below."
      : "";
    now.hidden = !now.textContent;
    const ev = $("det-events");
    ev.innerHTML = "";
    for (const e of [...(s.events || [])].reverse()) {
      const li = document.createElement("li");
      li.innerHTML = `<span class="time">${e.time}</span>`;
      li.append(document.createTextNode(e.text));
      ev.appendChild(li);
    }
    showPrediction(s.prediction && { ...s.prediction, modelTime: s.model_time });
    btnDetStart.disabled = s.running || trainingRunning;
    btnDetStop.disabled = !s.running;
    detLog.textContent = (s.tail || []).join("\n");
    detLog.scrollTop = detLog.scrollHeight;
    updateModeHint();
  } catch (e) {
    detState.textContent = "error: " + e.message;
  }
}

const trainCard = $("train-card");
const trainIntro = trainState.textContent;

function renderTrainResult(pr) {
  const box = $("train-result");
  box.innerHTML = "";
  if (pr.state !== "done") return;
  const lines = [];
  if (pr.accuracy !== null && pr.accuracy !== undefined) {
    const tested = Object.values(pr.per_label || {}).reduce((a, r) => a + r.tested, 0);
    const correct = Object.values(pr.per_label || {}).reduce((a, r) => a + r.correct, 0);
    lines.push(`<p>Test: it recognised <strong>${correct} of ${tested}</strong> photos it had not seen during training (${Math.round(pr.accuracy * 100)}%).</p>`);
  }
  const rows = Object.entries(pr.labels || {}).map(([name, n]) => {
    const r = (pr.per_label || {})[name];
    const score = r ? `${r.correct}/${r.tested} correct` : "not tested";
    const ok = r && r.tested && r.correct / r.tested >= 0.9;
    return `<tr><td>${name}</td><td>${n} photos</td><td class="${ok ? "ok" : "warn"}">${ok ? "✓" : "!"} ${score}</td></tr>`;
  });
  if (rows.length) lines.push(`<table class="train-table">${rows.join("")}</table>`);
  box.innerHTML = lines.join("");
}

async function pollTraining() {
  try {
    const s = await jsonFetch("/api/train/status");
    trainingRunning = !!s.running;
    btnTrain.disabled = s.running;
    trainLog.textContent = (s.tail || []).join("\n");
    trainLog.scrollTop = trainLog.scrollHeight;

    let pr = s.progress;
    if (s.pid === null || s.pid === undefined) {
      trainCard.hidden = true;
      trainState.textContent = trainIntro;
    } else {
      // Process died without writing a final state (crash / killed).
      if (!s.running && (!pr || pr.state === "running")) {
        pr = { ...(pr || {}), state: "error", step: "Training failed",
               message: "Training stopped unexpectedly. See the technical details below." };
      }
      pr = pr || { step: "Getting ready", message: "Starting up…", progress: 0 };
      trainCard.hidden = false;
      trainCard.className = pr.state || "running";
      trainState.textContent = s.running ? "Training… you can leave this page open or come back later." : "";
      $("train-step").textContent = pr.step || "";
      $("train-percent").textContent = s.running ? `${Math.round((pr.progress || 0) * 100)}%` :
        (pr.state === "done" && pr.duration ? `took ${pr.duration}` : "");
      $("train-bar-fill").style.width = `${Math.round((pr.progress || 0) * 100)}%`;
      $("train-message").textContent = pr.message || "";
      renderTrainResult(pr);
    }
    updateModeHint();
  } catch (e) {
    trainState.textContent = "Could not get the training status: " + e.message;
  }
}

async function pollCamera() {
  try {
    const s = await jsonFetch("/api/camera/status");
    if (s.open !== cameraOpen) {
      cameraOpen = s.open;
      showStream(s.open);  // also reconnects the preview after a camera hiccup
      updateCaptureButton();
      updateModeHint();
    }
  } catch { /* ignore */ }
}

function updateModeHint() {
  if (trainingRunning) {
    modeHint.textContent = "Training in progress. Detection is paused; you can still look through the camera.";
  } else if (!cameraOpen) {
    modeHint.textContent = "Waiting for the camera…";
  } else if (detectionRunning) {
    modeHint.textContent = "Detection is running. You can take photos at the same time: open a label and hit space.";
  } else {
    modeHint.textContent = "Open a label and hit space to take photos, or start detection.";
  }
}

function fmtModelTime(t) {
  return new Date(t * 1000).toLocaleString(undefined, {
    day: "numeric", month: "short", hour: "2-digit", minute: "2-digit",
  });
}

// What the model sees right now, shown on top of the camera preview. This is
// always the model from the last training: new photos only count after the next one.
const predictionEl = $("prediction");
function showPrediction(p) {
  if (!p) { predictionEl.hidden = true; return; }
  predictionEl.hidden = false;
  const when = p.modelTime ? fmtModelTime(p.modelTime) : "";
  predictionEl.textContent = `Model${when ? " of " + when : ""}: ${p.label} · ${Math.round(p.confidence * 100)}%`;
  predictionEl.classList.toggle("unsure", p.confidence <= 0.5);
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
updateCaptureButton();
pollCamera();
pollDetection();
pollTraining();
setInterval(() => {
  pollDetection();
  pollTraining();  // always: another browser may have started training
}, 2000);
setInterval(pollCamera, 3000);
setInterval(refreshSamples, 5000);
setInterval(refreshAudio, 10000);
