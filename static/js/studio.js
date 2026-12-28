/* Cat vs. Dog Studio — Real-time OpenCV Editor & CNN Client */

const DEFAULT_PARAMS = {
  crop_x: 0, crop_y: 0, crop_w: 100, crop_h: 100,
  rotate: 0, flip_h: false, flip_v: false,
  translate_x: 0, translate_y: 0, shear_x: 0, perspective: 0,
  scale: 1.0, interpolation: "linear",
  border_type: "none", border_size: 0, border_color: "#1c1c1e",
  brightness: 0, contrast: 0, highlights: 0, gamma: 1.0,
  saturation: 0, hue_shift: 0, color_space: "rgb",
  red_gain: 1.0, green_gain: 1.0, blue_gain: 1.0,
  sharpness: 0, noise_type: "none", noise_amount: 0,
  denoise_median: 0, sampling_factor: 1, bit_depth: 8,
};

const PRESETS = {
  low_light: { brightness: -58, contrast: -15, gamma: 0.65, noise_type: "gaussian", noise_amount: 42 },
  salt_pepper: { noise_type: "salt_pepper", noise_amount: 48, contrast: 12 },
  retro_2bit: { bit_depth: 2, saturation: -25, contrast: 18 },
  aliased: { sampling_factor: 6, sharpness: 15 },
  tilted_crop: { rotate: -18, perspective: 0.24, shear_x: 0.14, crop_x: 8, crop_y: 8, crop_w: 84, crop_h: 84 },
  bw_high_contrast: { color_space: "gray", contrast: 48, sharpness: 65, highlights: 20 },
};

const state = {
  params: { ...DEFAULT_PARAMS },
  sampleId: null,
  uploadedFile: null,
  originalPred: null,
  compareOpen: false,
  debounceTimer: null,
  latestDataUrl: "",
  activeRequest: 0,
};

const $ = (id) => document.getElementById(id);

function formatValue(key, val) {
  if (key === "rotate" || key === "hue_shift") return `${val}°`;
  if (key === "crop_x" || key === "crop_y" || key === "crop_w" || key === "crop_h" || key === "translate_x" || key === "translate_y") return `${val}%`;
  if (key === "scale" || key === "sampling_factor") return `${val}×`;
  if (key === "border_size") return `${val} px`;
  if (key === "bit_depth") return `${val}-bit`;
  if (key === "denoise_median") return Number(val) < 3 ? "Off" : `${val}px`;
  if (["gamma", "red_gain", "green_gain", "blue_gain", "shear_x", "perspective"].includes(key)) {
    return Number(val).toFixed(2);
  }
  return String(val);
}

function syncUIFromParams() {
  document.querySelectorAll("input[data-key]").forEach((input) => {
    const key = input.dataset.key;
    input.value = state.params[key];
    const out = $(`val-${key}`);
    if (out) out.textContent = formatValue(key, state.params[key]);
  });

  document.querySelectorAll(".segmented[data-select-key]").forEach((group) => {
    const key = group.dataset.selectKey;
    group.querySelectorAll(".seg").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.value === String(state.params[key]));
    });
  });

  $("btnFlipH").classList.toggle("active", Boolean(state.params.flip_h));
  $("btnFlipV").classList.toggle("active", Boolean(state.params.flip_v));
  $("borderTypeSelect").value = state.params.border_type;
}

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const pill = $("modelStatusPill");
    const text = $("modelStatusText");
    if (data.model_loaded) {
      pill.classList.add("live");
      text.textContent = "CNN Model Live";
      $("predNote").textContent = "Edit sliders to test how OpenCV transformations affect prediction confidence.";
    } else {
      pill.classList.remove("live");
      text.textContent = "Editor Ready · Model Missing";
    }
  } catch (err) {
    $("modelStatusText").textContent = "Server offline";
  }
}

async function loadSamples() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  const grid = $("sampleGrid");
  grid.innerHTML = "";
  data.samples.forEach((s, idx) => {
    const btn = document.createElement("button");
    btn.className = "sample-card";
    btn.dataset.id = s.id;
    btn.innerHTML = `
      <img src="${s.url}" alt="${s.title}" />
      <span class="sample-meta">
        <span class="sample-title">${s.title}</span>
        <span class="sample-sub">${s.subtitle}</span>
      </span>
    `;
    btn.addEventListener("click", () => selectSample(s.id));
    grid.appendChild(btn);
    if (idx === 0) selectSample(s.id);
  });
}

function selectSample(id) {
  state.sampleId = id;
  state.uploadedFile = null;
  document.querySelectorAll(".sample-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.id === id);
  });
  processImage(true);
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  state.uploadedFile = file;
  state.sampleId = null;
  document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("active"));
  processImage(true);
}

function scheduleProcess() {
  clearTimeout(state.debounceTimer);
  state.debounceTimer = setTimeout(() => processImage(false), 65);
}

async function processImage(includeOriginal = false) {
  if (!state.sampleId && !state.uploadedFile) return;

  const reqId = ++state.activeRequest;
  const form = new FormData();
  form.append("params", JSON.stringify(state.params));
  form.append("include_original", includeOriginal ? "true" : "false");
  if (state.uploadedFile) {
    form.append("file", state.uploadedFile);
  } else {
    form.append("sample_id", state.sampleId);
  }

  try {
    const res = await fetch("/api/process", { method: "POST", body: form });
    if (!res.ok) return;
    const data = await res.json();
    if (reqId !== state.activeRequest) return;

    state.latestDataUrl = data.edited_image;
    $("editedImg").src = data.edited_image;
    if (includeOriginal && data.original_image) {
      $("originalImg").src = data.original_image;
      state.originalPred = data.original_prediction;
    }

    // Telemetry strip
    const m = data.meta;
    $("teleProcessMs").textContent = `${m.process_time_ms.toFixed(1)} ms`;
    $("teleDims").textContent = `${m.width} × ${m.height}`;
    $("teleQuant").textContent = `${m.quantization_levels} levels (${state.params.bit_depth}-bit)`;
    $("teleSample").textContent = `${m.sampling_factor}×`;

    updatePrediction(data.prediction);
  } catch (err) {
    console.error("Processing error:", err);
  }
}

function updatePrediction(pred) {
  if (!pred || !pred.available) {
    $("predLabel").textContent = "Preview Mode";
    $("predConf").textContent = "No Model";
    $("teleInferMs").textContent = "— ms";
    $("barCat").style.width = "0%";
    $("barDog").style.width = "0%";
    $("numCat").textContent = "—";
    $("numDog").textContent = "—";
    $("predDelta").hidden = true;
    return;
  }

  $("teleInferMs").textContent = `${pred.inference_ms.toFixed(1)} ms`;
  $("predLabel").textContent = pred.label;
  $("predConf").textContent = `${pred.confidence.toFixed(1)}%`;
  $("barCat").style.width = `${pred.cat_prob}%`;
  $("barDog").style.width = `${pred.dog_prob}%`;
  $("numCat").textContent = `${pred.cat_prob.toFixed(1)}%`;
  $("numDog").textContent = `${pred.dog_prob.toFixed(1)}%`;

  const deltaEl = $("predDelta");
  if (state.originalPred && state.originalPred.available) {
    const flipped = state.originalPred.label !== pred.label;
    const diff = pred.confidence - state.originalPred.confidence;
    deltaEl.hidden = false;
    if (flipped) {
      deltaEl.className = "pred-delta";
      deltaEl.textContent = `Flipped from ${state.originalPred.label}!`;
    } else if (Math.abs(diff) >= 0.2) {
      deltaEl.className = diff >= 0 ? "pred-delta up" : "pred-delta";
      deltaEl.textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(1)}% vs Orig`;
    } else {
      deltaEl.hidden = true;
    }
  } else {
    deltaEl.hidden = true;
  }
}

function updateCompare(percent) {
  $("compareOverlay").style.clipPath = `inset(0 ${100 - percent}% 0 0)`;
  $("compareDivider").style.left = `${percent}%`;
}

function bindEvents() {
  // Tabs
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      $(`tab-${tab.dataset.tab}`).classList.add("active");
    });
  });

  // Range sliders
  document.querySelectorAll("input[data-key]").forEach((input) => {
    input.addEventListener("input", () => {
      const key = input.dataset.key;
      const val = Number(input.value);
      state.params[key] = val;
      const out = $(`val-${key}`);
      if (out) out.textContent = formatValue(key, val);
      scheduleProcess();
    });
  });

  // Segmented controls
  document.querySelectorAll(".segmented[data-select-key]").forEach((group) => {
    const key = group.dataset.selectKey;
    group.querySelectorAll(".seg").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.params[key] = btn.dataset.value;
        group.querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b === btn));
        scheduleProcess();
      });
    });
  });

  // Flip buttons
  $("btnFlipH").addEventListener("click", () => {
    state.params.flip_h = !state.params.flip_h;
    $("btnFlipH").classList.toggle("active", state.params.flip_h);
    scheduleProcess();
  });
  $("btnFlipV").addEventListener("click", () => {
    state.params.flip_v = !state.params.flip_v;
    $("btnFlipV").classList.toggle("active", state.params.flip_v);
    scheduleProcess();
  });

  // Border select
  $("borderTypeSelect").addEventListener("change", (e) => {
    state.params.border_type = e.target.value;
    if (e.target.value !== "none" && state.params.border_size === 0) {
      state.params.border_size = 18;
      syncUIFromParams();
    }
    scheduleProcess();
  });

  // Presets
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.params = { ...DEFAULT_PARAMS, ...PRESETS[btn.dataset.preset] };
      syncUIFromParams();
      processImage(false);
    });
  });

  // Reset
  $("btnReset").addEventListener("click", () => {
    state.params = { ...DEFAULT_PARAMS };
    syncUIFromParams();
    processImage(false);
  });

  // Compare toggle
  $("btnCompare").addEventListener("click", () => {
    state.compareOpen = !state.compareOpen;
    $("btnCompare").classList.toggle("active", state.compareOpen);
    $("compareOverlay").hidden = !state.compareOpen;
    $("compareDivider").hidden = !state.compareOpen;
    $("compareSlider").hidden = !state.compareOpen;
    $("badgeBefore").hidden = !state.compareOpen;
    $("badgeAfter").hidden = !state.compareOpen;
    if (state.compareOpen && !$("originalImg").src) {
      processImage(true);
    }
    updateCompare(Number($("compareSlider").value));
  });
  $("compareSlider").addEventListener("input", (e) => updateCompare(Number(e.target.value)));

  // Download
  $("btnDownload").addEventListener("click", () => {
    if (!state.latestDataUrl) return;
    const a = document.createElement("a");
    a.href = state.latestDataUrl;
    a.download = "cat_vs_dog_edited.jpg";
    a.click();
  });

  // Upload & Drag/Drop
  $("fileInput").addEventListener("change", (e) => handleFile(e.target.files[0]));
  const zone = $("uploadZone");
  ["dragenter", "dragover"].forEach((ev) => {
    zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("dragover"); });
  });
  ["dragleave", "drop"].forEach((ev) => {
    zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("dragover"); });
  });
  zone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
}

document.addEventListener("DOMContentLoaded", () => {
  syncUIFromParams();
  bindEvents();
  fetchStatus();
  loadSamples();
});
