const SLIDER_SPECS = [
  { key: "kp", label: "Steering Kp", min: 0.0, max: 3.0, step: 0.01, decimals: 2 },
  { key: "kd", label: "Steering Kd", min: 0.0, max: 1.0, step: 0.01, decimals: 2 },
  { key: "ki", label: "Steering Ki", min: 0.0, max: 0.5, step: 0.01, decimals: 2 },
  { key: "max_speed", label: "Max Speed %", min: 0, max: 100, step: 1, decimals: 0 },
  { key: "min_speed", label: "Min Speed %", min: 0, max: 100, step: 1, decimals: 0 },
  { key: "k_speed", label: "Turn Slowdown (k_speed)", min: 0, max: 100, step: 1, decimals: 0 },
  { key: "lookahead_ratio", label: "Lookahead Ratio", min: 0.1, max: 0.9, step: 0.01, decimals: 2 },
  { key: "ema_alpha", label: "EMA Smoothing", min: 0.1, max: 1.0, step: 0.05, decimals: 2 },
  { key: "target_offset", label: "Lane Target Offset", min: -0.8, max: 0.8, step: 0.02, decimals: 2 },
  { key: "roi_top_ratio", label: "ROI Top Ratio", min: 0.3, max: 0.8, step: 0.01, decimals: 2 },
  { key: "white_v_min", label: "White Min Brightness (V)", min: 100, max: 255, step: 1, decimals: 0 },
  { key: "white_s_max", label: "White Max Saturation (S)", min: 0, max: 120, step: 1, decimals: 0 },
];

const el = (id) => document.getElementById(id);

let isRunning = false;
let recordEnabled = true;
let debounceTimers = {};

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

function buildSliders() {
  const container = el("sliders-container");
  container.innerHTML = "";
  for (const spec of SLIDER_SPECS) {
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
      }, 120);
    });

    wrap.appendChild(label);
    wrap.appendChild(input);
    container.appendChild(wrap);
  }
}

function applyConfigToUi(cfg) {
  for (const spec of SLIDER_SPECS) {
    const input = el(`slider-${spec.key}`);
    const valSpan = el(`val-${spec.key}`);
    if (input && valSpan && cfg[spec.key] !== undefined) {
      const num = Number(cfg[spec.key]);
      input.value = String(num);
      valSpan.textContent = num.toFixed(spec.decimals);
    }
  }
  el("draw-debug-chk").checked = Boolean(cfg.draw_debug);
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

async function loadInitialData() {
  buildSliders();
  try {
    const [cfg, tracksData, videosData] = await Promise.all([
      fetchJson("/api/config"),
      fetchJson("/api/tracks"),
      fetchJson("/api/videos"),
    ]);
    applyConfigToUi(cfg);

    const trackSel = el("track-select");
    trackSel.innerHTML = "";
    for (const t of tracksData.tracks || []) {
      const opt = document.createElement("option");
      opt.value = t;
      opt.textContent = t;
      trackSel.appendChild(opt);
    }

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
  recordEnabled = Boolean(st.record_enabled);

  el("source-label").textContent = st.source || "unknown";
  el("fps-badge").textContent = `${Number(st.fps || 0).toFixed(0)} FPS`;
  el("latency-badge").textContent = `${Number(st.latency_ms || 0).toFixed(1)} ms`;

  el("timer-value").textContent = `${Number(st.remaining_sec || 0).toFixed(1)}s`;
  el("laps-value").textContent = String(st.laps ?? 0);
  el("best-lap-value").textContent = st.best_lap != null ? `${Number(st.best_lap).toFixed(1)}s` : "--";

  const wheel = Math.max(0, Math.min(100, Number(st.wheel ?? 50)));
  const speed = Math.max(0, Math.min(100, Number(st.speed ?? 0)));
  el("wheel-text").textContent = `Wheel: ${Math.round(wheel)}%`;
  el("speed-text").textContent = `Speed: ${Math.round(speed)}%`;
  el("wheel-marker").style.left = `${wheel}%`;
  el("speed-fill").style.width = `${speed}%`;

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
    runBtn.textContent = "STOP CAR";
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
    recInfo.textContent = `Saved ${st.last_recording.frame_count} frames to ${st.last_recording.output_dir}`;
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

function wireEvents() {
  el("toggle-run-btn").addEventListener("click", async () => {
    const endpoint = isRunning ? "/api/stop" : "/api/start";
    const st = await fetchJson(endpoint, { method: "POST" });
    updateStatusUi(st);
  });

  el("toggle-rec-btn").addEventListener("click", async () => {
    const st = await fetchJson("/api/record", {
      method: "POST",
      body: JSON.stringify({ enabled: !recordEnabled }),
    });
    updateStatusUi(st);
  });

  el("draw-debug-chk").addEventListener("change", (ev) => {
    pushConfigUpdate({ draw_debug: ev.target.checked });
  });

  el("reset-cfg-btn").addEventListener("click", async () => {
    const cfg = await fetchJson("/api/config/reset", { method: "POST" });
    applyConfigToUi(cfg);
  });

  el("source-kind").addEventListener("change", (ev) => {
    const kind = ev.target.value;
    el("sim-opts").classList.toggle("hidden", kind !== "sim");
    el("video-opts").classList.toggle("hidden", kind !== "video");
    el("car-opts").classList.toggle("hidden", kind !== "car");
  });

  el("apply-source-btn").addEventListener("click", async () => {
    const kind = el("source-kind").value;
    const payload = { kind };
    if (kind === "sim") {
      payload.track = el("track-select").value;
      payload.mirror = el("mirror-chk").checked;
    } else if (kind === "video") {
      payload.path = el("video-select").value;
    }
    const st = await fetchJson("/api/source", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    updateStatusUi(st);
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  await loadInitialData();
  wireEvents();
  await pollStatus();
  setInterval(pollStatus, 200);
});
