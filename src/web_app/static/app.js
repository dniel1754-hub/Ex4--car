const DRIVE_SLIDERS = [
  { key: "kp", label: "Steering Kp (Responsiveness)", min: 0.0, max: 3.0, step: 0.01, decimals: 2 },
  { key: "kd", label: "Steering Kd (Damping)", min: 0.0, max: 1.0, step: 0.01, decimals: 2 },
  { key: "ki", label: "Steering Ki", min: 0.0, max: 0.5, step: 0.01, decimals: 2 },
  { key: "steering_trim", label: "Steering Trim (Center Offset)", min: -15, max: 15, step: 0.5, decimals: 1 },
  { key: "lookahead_cm", label: "Look-ahead cm (black-line boards)", min: 6, max: 22, step: 0.5, decimals: 1 },
  { key: "wide_entry_cm", label: "Wide Corner Entry cm (black-line boards)", min: 0, max: 5, step: 0.5, decimals: 1 },
  { key: "recovery_sec", label: "Keep Turning When Line Lost (s)", min: 0, max: 5, step: 0.25, decimals: 2 },
  { key: "latency_sec", label: "Delay Compensation (s)", min: 0, max: 1, step: 0.05, decimals: 2 },
  { key: "ground_kp", label: "Steering Strength (black-line boards)", min: 0, max: 3, step: 0.05, decimals: 2 },
  { key: "max_speed", label: "Max Speed %", min: 0, max: 100, step: 1, decimals: 0 },
  { key: "min_speed", label: "Min Turn Speed %", min: 0, max: 100, step: 1, decimals: 0 },
  { key: "k_speed", label: "Turn Slowdown (k_speed)", min: 0, max: 100, step: 1, decimals: 0 },
  { key: "lookahead_ratio", label: "Lookahead Ratio", min: 0.10, max: 0.90, step: 0.01, decimals: 2 },
];

const VISION_SLIDERS = [
  { key: "roi_top_ratio", label: "ROI Top Crop (Horizon)", min: 0.30, max: 0.80, step: 0.01, decimals: 2 },
  { key: "ema_alpha", label: "EMA Line Smoothing", min: 0.10, max: 1.00, step: 0.05, decimals: 2 },
  { key: "target_offset", label: "Lane Center Offset", min: -0.60, max: 0.60, step: 0.02, decimals: 2 },
  { key: "white_v_min", label: "White Line Min Brightness (V)", min: 90, max: 255, step: 1, decimals: 0 },
  { key: "white_s_max", label: "White Line Max Saturation (S)", min: 0, max: 120, step: 1, decimals: 0 },
  { key: "dark_v_max", label: "Black Line Max Brightness (V)", min: 30, max: 165, step: 1, decimals: 0 },
  { key: "dark_contrast_min", label: "Black Line Min Contrast", min: 15, max: 100, step: 1, decimals: 0 },
];

const ALL_SLIDERS = [...DRIVE_SLIDERS, ...VISION_SLIDERS];

const TRACK_META = {
  course_mat: { label: "Course Mat", color: "#ef4444" },
  pink_board: { label: "Pink Board", color: "#f472b6" },
  white_board: { label: "White Board #1", color: "#f8fafc" },
  double_hairpin: { label: "Double Hairpin", color: "#f59e0b" },
  s_chicane: { label: "S-Chicane", color: "#38bdf8" },
  grand_prix: { label: "Grand Prix", color: "#a855f7" },
  oval: { label: "Oval", color: "#22c55e" },
  wavy: { label: "Wavy", color: "#14b8a6" },
};

const el = (id) => document.getElementById(id);

let isRunning = false;
let recordEnabled = true;
let activeTrack = "course_mat";
let activeModeKind = "sim";
let currentDebug = false;
let debounceTimers = {};

// Resilient video stream manager: uses MJPEG first, auto-retries on startup races,
// and seamlessly falls back to live /api/snapshot.jpg frames if MJPEG is blocked.
let streamMode = "mjpeg";
let mjpegRetries = 0;
let snapshotLoopActive = false;
let lastBlobUrl = null;

function startVideoStream() {
  const img = el("stream-img");
  if (!img) return;
  snapshotLoopActive = false;
  streamMode = "mjpeg";
  img.src = `/video.mjpg?t=${Date.now()}`;

  // Watchdog: if MJPEG fails to paint a real frame within 1.5s, retry once then fall back.
  setTimeout(() => {
    if (streamMode !== "mjpeg") return;
    if (img.naturalWidth > 0) return;
    if (mjpegRetries < 1) {
      mjpegRetries += 1;
      startVideoStream();
    } else {
      startSnapshotFallback();
    }
  }, 1500);
}

function startSnapshotFallback() {
  if (snapshotLoopActive) return;
  streamMode = "snapshot";
  snapshotLoopActive = true;
  const img = el("stream-img");

  async function pumpFrame() {
    if (!snapshotLoopActive) return;
    try {
      const res = await fetch(`/api/snapshot.jpg?t=${Date.now()}`, { cache: "no-store" });
      if (res.ok) {
        const blob = await res.blob();
        if (blob.size > 100) {
          const url = URL.createObjectURL(blob);
          const prev = lastBlobUrl;
          lastBlobUrl = url;
          img.src = url;
          if (prev) setTimeout(() => URL.revokeObjectURL(prev), 200);
        }
      }
    } catch (_) {
      // Retry silently on next tick
    }
    if (snapshotLoopActive) {
      setTimeout(pumpFrame, 40);
    }
  }
  pumpFrame();
}

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

function buildSliderGroup(containerId, specs) {
  const container = el(containerId);
  container.innerHTML = "";
  for (const spec of specs) {
    const wrap = document.createElement("div");
    wrap.className = "slider-item";

    const label = document.createElement("label");
    label.htmlFor = `slider-${spec.key}`;
    const title = document.createElement("span");
    title.textContent = spec.label;
    const valSpan = document.createElement("strong");
    valSpan.id = `val-${spec.key}`;
    label.appendChild(title);
    label.appendChild(valSpan);

    const input = document.createElement("input");
    input.type = "range";
    input.id = `slider-${spec.key}`;
    input.min = String(spec.min);
    input.max = String(spec.max);
    input.step = String(spec.step);

    input.addEventListener("input", () => {
      const num = Number(input.value);
      valSpan.textContent = num.toFixed(spec.decimals);
      clearTimeout(debounceTimers[spec.key]);
      debounceTimers[spec.key] = setTimeout(() => {
        pushConfigUpdate({ [spec.key]: num });
      }, 110);
    });

    wrap.appendChild(label);
    wrap.appendChild(input);
    container.appendChild(wrap);
  }
}

function applyConfigToUi(cfg) {
  for (const spec of ALL_SLIDERS) {
    const input = el(`slider-${spec.key}`);
    const valSpan = el(`val-${spec.key}`);
    if (input && valSpan && cfg[spec.key] !== undefined) {
      const num = Number(cfg[spec.key]);
      input.value = String(num);
      valSpan.textContent = num.toFixed(spec.decimals);
    }
  }
  currentDebug = Boolean(cfg.draw_debug);
  el("draw-debug-chk").checked = currentDebug;
  const qBtn = el("quick-debug-btn");
  qBtn.textContent = currentDebug ? "Debug: ON" : "Debug: OFF";
  qBtn.classList.toggle("active", currentDebug);

  const mode = (cfg.line_mode || "auto").toLowerCase();
  document.querySelectorAll("#line-mode-seg .seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
}

function applyCarConfigToUi(ccfg) {
  if (!ccfg) return;
  if (ccfg.car_ip) el("car-ip").value = ccfg.car_ip;
  if (ccfg.control_port) el("car-port").value = String(ccfg.control_port);
  if (ccfg.rtsp_url) el("car-rtsp").value = ccfg.rtsp_url;
  if (ccfg.throttle_max_forward !== undefined) {
    el("car-max-thr").value = String(ccfg.throttle_max_forward);
    el("car-max-thr-val").textContent = String(ccfg.throttle_max_forward);
    el("car-steer-range").value = String(ccfg.steer_max - 128);
    el("car-steer-range-val").textContent = String(ccfg.steer_max - 128);
  }
  el("car-inv-steer").checked = Boolean(ccfg.invert_steering);
  el("car-inv-thr").checked = Boolean(ccfg.invert_throttle);
  el("car-low-delay").checked = ccfg.low_delay_video !== false;
}

async function pushConfigUpdate(patch) {
  try {
    const updated = await fetchJson("/api/config", {
      method: "POST",
      body: JSON.stringify(patch),
    });
    applyConfigToUi(updated);
  } catch (err) {
    console.error("Config update failed:", err);
  }
}

function setModeTab(kind) {
  activeModeKind = kind;
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.kind === kind);
  });
  el("panel-sim").classList.toggle("hidden", kind !== "sim");
  el("panel-video").classList.toggle("hidden", kind !== "video");
  el("panel-car").classList.toggle("hidden", kind !== "car");
}

function renderTrackChips(tracks) {
  const container = el("track-chips");
  container.innerHTML = "";
  for (const name of tracks) {
    const meta = TRACK_META[name] || { label: name, color: "#94a3b8" };
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "track-chip" + (name === activeTrack ? " active" : "");
    btn.dataset.track = name;

    const dot = document.createElement("span");
    dot.className = "track-swatch";
    dot.style.background = meta.color;

    const lbl = document.createElement("span");
    lbl.textContent = meta.label;

    btn.appendChild(dot);
    btn.appendChild(lbl);
    btn.addEventListener("click", () => switchSimTrack(name));
    container.appendChild(btn);
  }
}

function highlightActiveTrack(trackName) {
  activeTrack = trackName;
  document.querySelectorAll(".track-chip").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.track === trackName);
  });
}

async function switchSimTrack(trackName) {
  highlightActiveTrack(trackName);
  const mirror = el("mirror-chk").checked;
  try {
    const st = await fetchJson("/api/source", {
      method: "POST",
      body: JSON.stringify({ kind: "sim", track: trackName, mirror }),
    });
    updateStatusUi(st);
  } catch (err) {
    console.error("Track switch failed:", err);
  }
}

async function loadInitialData() {
  buildSliderGroup("sliders-drive", DRIVE_SLIDERS);
  buildSliderGroup("sliders-vision", VISION_SLIDERS);
  try {
    const [cfg, tracksData, videosData, carCfg] = await Promise.all([
      fetchJson("/api/config"),
      fetchJson("/api/tracks"),
      fetchJson("/api/videos"),
      fetchJson("/api/car/config"),
    ]);
    applyConfigToUi(cfg);
    applyCarConfigToUi(carCfg);
    renderTrackChips(tracksData.tracks || []);

    const vidSel = el("video-select");
    vidSel.innerHTML = "";
    const videos = videosData.videos || [];
    if (videos.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No .mp4 files in videos/";
      vidSel.appendChild(opt);
    } else {
      for (const v of videos) {
        const opt = document.createElement("option");
        opt.value = v;
        opt.textContent = v;
        vidSel.appendChild(opt);
      }
    }
  } catch (err) {
    console.error("Failed initial load:", err);
  }
}

function updateStatusUi(st) {
  isRunning = Boolean(st.running);
  if (st.version) el("version-chip").textContent = `v${st.version}`;
  recordEnabled = Boolean(st.record_enabled);

  const srcName = st.source || "unknown";
  el("source-label").textContent = srcName;

  if (srcName.startsWith("sim:")) {
    const raw = srcName.slice(4);
    const isMirror = raw.endsWith("_mirror");
    const trk = isMirror ? raw.slice(0, -7) : raw;
    highlightActiveTrack(trk);
  }

  const visionChip = el("vision-mode-chip");
  visionChip.textContent =
    st.active_line_mode === "dark"
      ? "Vision: Black Line (Bright Board)"
      : "Vision: White Line (Dark Mat)";

  el("fps-badge").textContent = `${Number(st.fps || 0).toFixed(0)} FPS`;
  el("latency-badge").textContent = `${Number(st.latency_ms || 0).toFixed(1)} ms`;
  el("cue-badge").textContent = `cue: ${st.source_cue || "--"}`;

  const rem = Number(st.remaining_sec ?? 60);
  const timerEl = el("timer-value");
  timerEl.textContent = `${rem.toFixed(1)}s`;
  timerEl.className = rem <= 10 && isRunning ? "val-amber" : "val-cyan";

  el("laps-value").textContent = String(st.laps ?? 0);
  el("best-lap-value").textContent = st.best_lap != null ? `${Number(st.best_lap).toFixed(1)}s` : "--";

  const deps = Number(st.departures ?? 0);
  const depEl = el("departures-value");
  depEl.textContent = String(deps);
  depEl.className = deps === 0 ? "val-green" : "val-red";

  const wheel = Math.max(0, Math.min(100, Number(st.wheel ?? 50)));
  const speed = Math.max(0, Math.min(100, Number(st.speed ?? 0)));
  el("wheel-text").textContent = `Wheel: ${Math.round(wheel)}%`;
  el("speed-text").textContent = `Speed: ${Math.round(speed)}%`;
  el("wheel-marker").style.left = `${wheel}%`;
  el("speed-fill").style.width = `${speed}%`;

  // Rotate steering wheel SVG (-75 deg full left to +75 deg full right)
  const angle = ((wheel - 50) / 50) * 75;
  el("wheel-svg").style.transform = `rotate(${angle.toFixed(1)}deg)`;

  const pill = el("status-pill");
  const statusText = st.status || "STOPPED";
  pill.textContent = statusText;
  pill.className = "pill";
  if (st.failsafe_active || statusText === "FAILSAFE") {
    pill.classList.add("pill-failsafe");
  } else if (statusText === "MEMORY") {
    pill.classList.add("pill-memory");
  } else if (isRunning) {
    pill.classList.add("pill-running");
  } else {
    pill.classList.add("pill-stopped");
  }

  el("rec-live-chip").classList.toggle("hidden", !st.recording);

  const fsBanner = el("failsafe-banner");
  if (st.failsafe_active) {
    fsBanner.classList.remove("hidden");
    el("failsafe-reason").textContent = (st.failsafe_reason || "ACTIVE").toUpperCase();
  } else {
    fsBanner.classList.add("hidden");
  }

  const errBanner = el("error-banner");
  if (st.error) {
    errBanner.classList.remove("hidden");
    errBanner.textContent = st.error;
  } else {
    errBanner.classList.add("hidden");
  }

  const runBtn = el("toggle-run-btn");
  if (isRunning) {
    runBtn.textContent = "EMERGENCY STOP";
    runBtn.className = "btn btn-stop";
  } else {
    runBtn.textContent = "START RACE";
    runBtn.className = "btn btn-start";
  }

  const recBtn = el("toggle-rec-btn");
  recBtn.classList.toggle("active", recordEnabled);
  recBtn.setAttribute("aria-pressed", String(recordEnabled));
  el("rec-btn-label").textContent = st.recording ? "RECORDING" : (recordEnabled ? "REC ON" : "REC OFF");

  const recInfo = el("recording-info");
  if (!st.recording && st.last_recording && st.last_recording.output_dir) {
    recInfo.classList.remove("hidden");
    recInfo.textContent = `Saved ${st.last_recording.frame_count} synced frames -> ${st.last_recording.output_dir}`;
  } else {
    recInfo.classList.add("hidden");
  }
}

async function pollStatus() {
  try {
    const st = await fetchJson("/api/status");
    updateStatusUi(st);
  } catch (err) {
    console.warn("Status poll error:", err);
  }
}

async function toggleRun() {
  const endpoint = isRunning ? "/api/stop" : "/api/start";
  const st = await fetchJson(endpoint, { method: "POST" });
  updateStatusUi(st);
}

function collectCarConfigPayload() {
  return {
    car_ip: el("car-ip").value.trim(),
    control_port: Number(el("car-port").value || 23458),
    rtsp_url: el("car-rtsp").value.trim(),
    throttle_max_forward: Number(el("car-max-thr").value || 160),
    steer_min: 128 - Number(el("car-steer-range").value || 64),
    steer_max: 128 + Number(el("car-steer-range").value || 64),
    invert_steering: el("car-inv-steer").checked,
    invert_throttle: el("car-inv-thr").checked,
    low_delay_video: el("car-low-delay").checked,
  };
}

function wireEvents() {
  el("toggle-run-btn").addEventListener("click", toggleRun);

  el("toggle-rec-btn").addEventListener("click", async () => {
    const st = await fetchJson("/api/record", {
      method: "POST",
      body: JSON.stringify({ enabled: !recordEnabled }),
    });
    updateStatusUi(st);
  });

  el("reset-sim-btn").addEventListener("click", async () => {
    const st = await fetchJson("/api/reset", { method: "POST" });
    updateStatusUi(st);
  });

  el("quick-debug-btn").addEventListener("click", () => {
    pushConfigUpdate({ draw_debug: !currentDebug });
  });

  el("draw-debug-chk").addEventListener("change", (ev) => {
    pushConfigUpdate({ draw_debug: ev.target.checked });
  });

  el("reset-cfg-btn").addEventListener("click", async () => {
    const cfg = await fetchJson("/api/config/reset", { method: "POST" });
    applyConfigToUi(cfg);
  });

  // Mode Tabs
  document.querySelectorAll(".mode-tab").forEach((tab) => {
    tab.addEventListener("click", () => setModeTab(tab.dataset.kind));
  });

  // Mirror checkbox re-applies active sim track immediately
  el("mirror-chk").addEventListener("change", () => {
    if (activeModeKind === "sim") {
      switchSimTrack(activeTrack);
    }
  });

  // Load Video button
  el("load-video-btn").addEventListener("click", async () => {
    const path = el("video-select").value;
    if (!path) return;
    const st = await fetchJson("/api/source", {
      method: "POST",
      body: JSON.stringify({ kind: "video", path }),
    });
    updateStatusUi(st);
  });

  // Connect to Real RC Car
  el("connect-car-btn").addEventListener("click", async () => {
    const car_config = collectCarConfigPayload();
    const st = await fetchJson("/api/source", {
      method: "POST",
      body: JSON.stringify({ kind: "car", car_config }),
    });
    updateStatusUi(st);
  });

  // Save Real Car Hardware Calibration
  el("car-max-thr").addEventListener("input", (ev) => {
    el("car-max-thr-val").textContent = ev.target.value;
  });

  el("car-steer-range").addEventListener("input", (ev) => {
    el("car-steer-range-val").textContent = ev.target.value;
  });

  el("save-car-cfg-btn").addEventListener("click", async () => {
    const updated = await fetchJson("/api/car/config", {
      method: "POST",
      body: JSON.stringify(collectCarConfigPayload()),
    });
    applyCarConfigToUi(updated);
    el("bench-feedback").textContent = "Calibration saved";
  });

  // Bench Test Buttons
  document.querySelectorAll(".bench-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const action = btn.dataset.action;
      const fb = el("bench-feedback");
      fb.textContent = `Testing ${action}...`;
      try {
        const res = await fetchJson("/api/car/test", {
          method: "POST",
          body: JSON.stringify({ action }),
        });
        fb.textContent = res.ok
          ? `Sent ${action} (${res.mode})`
          : (res.detail || "Stopped");
      } catch (err) {
        fb.textContent = "Stop race before testing";
      }
    });
  });

  // Track Line Color Mode Segmented Control
  document.querySelectorAll("#line-mode-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      pushConfigUpdate({ line_mode: btn.dataset.mode });
    });
  });

  // Live Tuning Sub-Tabs (Drive vs Vision)
  document.querySelectorAll(".tune-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const grp = tab.dataset.group;
      document.querySelectorAll(".tune-tab").forEach((t) => {
        t.classList.toggle("active", t.dataset.group === grp);
      });
      el("sliders-drive").classList.toggle("hidden", grp !== "drive");
      el("sliders-vision").classList.toggle("hidden", grp !== "vision");
    });
  });

  // Keyboard Space shortcut for Start / Emergency Stop (when not typing in inputs)
  window.addEventListener("keydown", (ev) => {
    if (ev.code === "Space" && !["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(ev.target.tagName)) {
      ev.preventDefault();
      toggleRun();
    }
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  const img = el("stream-img");
  if (img) {
    img.addEventListener("error", () => {
      if (streamMode === "mjpeg") {
        if (mjpegRetries < 1) {
          mjpegRetries += 1;
          setTimeout(startVideoStream, 450);
        } else {
          startSnapshotFallback();
        }
      }
    });
  }
  startVideoStream();
  await loadInitialData();
  wireEvents();
  try {
    const st = await fetchJson("/api/status");
    updateStatusUi(st);
    if (st.source_kind) {
      setModeTab(st.source_kind);
    }
  } catch (err) {
    console.warn("Initial status error:", err);
  }
  setInterval(pollStatus, 200);
});
