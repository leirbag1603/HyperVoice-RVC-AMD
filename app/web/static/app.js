const state = {
  config: null,
  slots: [],
  activeSlot: null,
  devices: null,
  presets: {},
  hardware: null,
  running: false,
  passthrough: false,
  muted: false,
  lastServerError: null,
  busy: false,
  onlyFavorites: false,
};

const $ = (id) => document.getElementById(id);

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

function showError(msg) {
  const el = $("error-banner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.textContent = msg;
    el.classList.remove("hidden");
  }
}

function debounce(fn, ms = 160) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

function dbToPercent(db) {
  return Math.max(0, Math.min(100, ((db + 90) / 90) * 100));
}

function setBusy(flag, startLabel = null) {
  state.busy = flag;
  const btn = $("btn-start");
  btn.disabled = flag;
  if (flag && startLabel) btn.textContent = startLabel;
  document.querySelectorAll(".preset-btn").forEach((b) => (b.disabled = flag));
}

function renderPresets() {
  const wrap = $("presets-container");
  wrap.innerHTML = "";
  for (const [key, p] of Object.entries(state.presets)) {
    const btn = document.createElement("button");
    btn.className = "preset-btn";
    btn.innerHTML = `<div class="p-title">${p.label}</div><div class="p-desc">${p.description}</div>`;
    btn.onclick = async () => {
      if (state.busy) return;
      try {
        setBusy(true);
        showError(null);
        const res = await api(`/api/presets/${key}`, { method: "POST" });
        state.config = res.config;
        if (res.hardware) state.hardware = res.hardware;
        syncControlsFromState();
      } catch (e) {
        showError(e.message);
      } finally {
        setBusy(false);
      }
    };
    wrap.appendChild(btn);
  }
}

function renderSlots() {
  const query = $("model-search").value.trim().toLowerCase();
  const grid = $("models-grid");
  grid.innerHTML = "";

  const favCount = state.slots.filter((s) => s.favorite).length;
  $("fav-count").textContent = favCount;
  $("btn-filter-fav").classList.toggle("active", state.onlyFavorites);

  const filtered = state.slots
    .filter((s) => (!state.onlyFavorites || s.favorite) && s.name.toLowerCase().includes(query))
    .sort((a, b) => (b.favorite ? 1 : 0) - (a.favorite ? 1 : 0) || a.slot_index - b.slot_index);

  $("slot-count").textContent = state.onlyFavorites
    ? `${filtered.length}/${state.slots.length}`
    : state.slots.length;

  if (filtered.length === 0) {
    const empty = document.createElement("div");
    empty.className = "models-empty";
    if (state.slots.length === 0) {
      empty.textContent = "Aún no tienes modelos de voz importados. Pulsa '+ Importar .pth' para añadir tu primera voz RVC.";
    } else {
      empty.textContent = state.onlyFavorites
        ? "No hay voces favoritas que coincidan con la búsqueda. Pulsa ☆ en cualquier voz para marcarla."
        : "No se encontraron voces con ese nombre.";
    }
    grid.appendChild(empty);
    return;
  }

  for (const slot of filtered) {
    const card = document.createElement("div");
    const activeCls = slot.slot_index === state.config?.current_slot_index ? "active" : "";
    const favCls = slot.favorite ? "is-fav" : "";
    card.className = `model-card ${activeCls} ${favCls}`.trim();
    const thumb = slot.has_icon
      ? `<img class="model-thumb" src="/api/slots/${slot.slot_index}/icon" alt="" loading="lazy" />`
      : `<div class="model-thumb">${slot.name.slice(0, 2).toUpperCase()}</div>`;

    const idxTag = slot.has_index ? `<span class="tag-idx">IDX ${slot.index_size_mb}MB</span>` : "";
    card.innerHTML = `
      <button type="button" class="btn-fav-card ${favCls}" title="${slot.favorite ? "Quitar de favoritos" : "Añadir a favoritos"}" aria-label="Favorito">${slot.favorite ? "★" : "☆"}</button>
      ${thumb}
      <div class="model-info">
        <div class="model-name" title="${slot.name}">${slot.name}</div>
        <div class="model-meta">
          <span>#${slot.slot_index} • ${Math.round(slot.sample_rate / 1000)}k</span>
          ${idxTag}
        </div>
      </div>
    `;
    const favBtn = card.querySelector(".btn-fav-card");
    favBtn.onclick = (e) => {
      e.stopPropagation();
      toggleFavorite(slot.slot_index);
    };
    card.onclick = () => selectSlot(slot.slot_index);
    grid.appendChild(card);
  }
}

async function toggleFavorite(slotIndex) {
  try {
    showError(null);
    const res = await api(`/api/slots/${slotIndex}/favorite`, { method: "POST" });
    if (res.slot) {
      const idx = state.slots.findIndex((s) => s.slot_index === slotIndex);
      if (idx >= 0) state.slots[idx] = res.slot;
      if (state.activeSlot && state.activeSlot.slot_index === slotIndex) {
        state.activeSlot = res.slot;
      }
      renderSlots();
      syncControlsFromState();
    }
  } catch (e) {
    showError(e.message);
  }
}

async function selectSlot(slotIndex) {
  if (state.busy) return;
  try {
    setBusy(true);
    showError(null);
    const res = await api(`/api/slots/${slotIndex}/select`, { method: "POST" });
    state.config.current_slot_index = slotIndex;
    state.activeSlot = res.slot;
    const idx = state.slots.findIndex((s) => s.slot_index === slotIndex);
    if (idx >= 0 && res.slot) state.slots[idx] = res.slot;
    renderSlots();
    syncControlsFromState();
  } catch (e) {
    showError(e.message);
  } finally {
    setBusy(false);
  }
}

function matchDeviceInList(list, currentName) {
  if (!currentName) return "";
  const cur = currentName.trim().toLowerCase();
  const pref = cur.slice(0, 24);
  const exact = list.find((d) => d.name.trim().toLowerCase() === cur);
  if (exact) return exact.name;
  const partial = list.find((d) => {
    const dn = d.name.trim().toLowerCase();
    return dn.includes(cur) || cur.includes(dn) || (pref.length >= 8 && dn.startsWith(pref));
  });
  return partial ? partial.name : (list[0]?.name || "");
}

function populateDevices() {
  if (!state.devices || !state.config) return;
  const hostApiSel = $("sel-host-api");
  hostApiSel.innerHTML = "";
  for (const apiName of state.devices.host_apis) {
    const opt = document.createElement("option");
    opt.value = apiName;
    opt.textContent = apiName;
    hostApiSel.appendChild(opt);
  }
  hostApiSel.value = state.config.host_api_preference;
  if (!hostApiSel.value && state.devices.host_apis.length) {
    hostApiSel.value = state.devices.host_apis[0];
  }

  const prefApi = hostApiSel.value;
  const fillSelect = (sel, list, currentName, includeNone = false) => {
    sel.innerHTML = "";
    if (includeNone) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Desactivado";
      sel.appendChild(opt);
    }
    const filtered = list.filter((d) => d.host_api === prefApi);
    const pool = filtered.length ? filtered : list;

    const seen = new Set();
    for (const d of pool) {
      if (seen.has(d.name)) continue;
      seen.add(d.name);
      const opt = document.createElement("option");
      opt.value = d.name;
      opt.textContent = `${d.name} (${Math.round(d.default_samplerate / 1000)}k)`;
      sel.appendChild(opt);
    }
    const matched = includeNone && !currentName ? "" : matchDeviceInList(pool, currentName);
    sel.value = matched;
    return matched;
  };

  const inMatched = fillSelect($("sel-input-dev"), state.devices.inputs, state.config.input_device_name);
  const outMatched = fillSelect($("sel-output-dev"), state.devices.outputs, state.config.output_device_name);
  const monMatched = fillSelect($("sel-monitor-dev"), state.devices.outputs, state.config.monitor_device_name, true);
  return { inMatched, outMatched, monMatched };
}

function syncControlsFromState() {
  const cfg = state.config;
  const slot = state.activeSlot;
  if (!cfg) return;

  if (slot) {
    $("active-slot-name").textContent = `#${slot.slot_index} ${slot.name}`;
    const favActiveBtn = $("btn-fav-active");
    favActiveBtn.classList.toggle("is-fav", Boolean(slot.favorite));
    favActiveBtn.textContent = slot.favorite ? "★ Favorita" : "☆ Favorita";
    $("rng-pitch").value = slot.pitch_shift;
    $("val-pitch").textContent = `${slot.pitch_shift > 0 ? "+" : ""}${slot.pitch_shift} st`;
    $("rng-index").value = slot.index_ratio;
    $("val-index").textContent = Number(slot.index_ratio).toFixed(2);
    $("rng-protect").value = slot.protect_ratio;
    $("val-protect").textContent = Number(slot.protect_ratio).toFixed(2);
    $("rng-rms").value = slot.rms_mix_rate;
    $("val-rms").textContent = Number(slot.rms_mix_rate).toFixed(2);
    $("rng-formant").value = slot.formant_shift;
    $("val-formant").textContent = `${Number(slot.formant_shift).toFixed(1)} st`;
  }

  $("rng-gate").value = cfg.noise_gate_db;
  $("val-gate").textContent = `${cfg.noise_gate_db} dB`;
  $("gate-marker").style.left = `${dbToPercent(cfg.noise_gate_db)}%`;

  $("rng-ingain").value = cfg.input_gain_db;
  $("val-ingain").textContent = `${cfg.input_gain_db} dB`;
  $("rng-outgain").value = cfg.output_gain_db;
  $("val-outgain").textContent = `${cfg.output_gain_db} dB`;

  $("sel-pitch-engine").value = cfg.pitch_estimator;
  if ($("sel-compute-mode")) {
    $("sel-compute-mode").value = cfg.compute_mode || "auto";
    const dmlOpt = $("sel-compute-mode").querySelector('option[value="directml"]');
    if (dmlOpt && state.hardware) {
      dmlOpt.disabled = !state.hardware.directml_available;
      dmlOpt.textContent = state.hardware.directml_available
        ? "GPU AMD / DirectML (Híbrido)"
        : "GPU AMD / DirectML (No disponible)";
    }
    const cudaOpt = $("sel-compute-mode").querySelector('option[value="cuda"]');
    if (cudaOpt && state.hardware) {
      cudaOpt.disabled = !state.hardware.cuda_available;
      cudaOpt.textContent = state.hardware.cuda_available
        ? "GPU NVIDIA (CUDA)"
        : "GPU NVIDIA (No detectada)";
    }
  }
  if ($("chk-cpu-skip-idx")) {
    $("chk-cpu-skip-idx").checked = Boolean(cfg.cpu_skip_index ?? true);
  }
  $("chk-hp").checked = cfg.enable_high_pass;
  $("chk-limiter").checked = cfg.enable_limiter;

  if (state.hardware) {
    const badge = $("badge-engine");
    if (badge) {
      badge.textContent = state.hardware.tier_label || "AUTO";
      badge.classList.toggle("mode-cpu", state.hardware.device_type === "cpu");
      badge.classList.toggle("mode-dml", state.hardware.device_type === "directml");
      badge.classList.toggle(
        "mode-fp32",
        state.hardware.device_type === "cuda" && !state.hardware.allow_fp16
      );
    }
    const hint = $("hw-profile-hint");
    if (hint) {
      hint.textContent = state.hardware.description || "";
    }
  }

  $("rng-block").value = Math.round(cfg.block_time * 1000);
  $("val-block").textContent = `${Math.round(cfg.block_time * 1000)} ms`;
  $("rng-extra").value = Math.round(cfg.extra_time * 1000);
  $("val-extra").textContent = `${Math.round(cfg.extra_time * 1000)} ms`;
  $("rng-crossfade").value = Math.round(cfg.crossfade_time * 1000);
  $("val-crossfade").textContent = `${Math.round(cfg.crossfade_time * 1000)} ms`;
  $("rng-ceiling").value = cfg.max_queue_blocks;
  $("val-ceiling").textContent = `${Number(cfg.max_queue_blocks).toFixed(1)}x`;
}

function drawSparkline(history, budgetMs) {
  const canvas = $("perf-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const maxY = Math.max(budgetMs * 1.15, ...(history.length ? history : [40]));
  // Budget threshold line
  const budgetY = h - (budgetMs / maxY) * (h - 8) - 4;
  ctx.strokeStyle = "rgba(245, 158, 11, 0.45)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(0, budgetY);
  ctx.lineTo(w, budgetY);
  ctx.stroke();
  ctx.setLineDash([]);

  if (history.length < 2) return;
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((v, i) => {
    const x = (i / Math.max(1, history.length - 1)) * (w - 4) + 2;
    const y = h - (v / maxY) * (h - 8) - 4;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function updateTelemetry(t) {
  state.running = t.running;
  state.passthrough = t.passthrough;
  state.muted = t.muted;

  if (t.last_error) {
    state.lastServerError = t.last_error;
    showError(t.last_error);
  } else if (state.lastServerError) {
    state.lastServerError = null;
    showError(null);
  }

  const btnStart = $("btn-start");
  if (!state.busy) {
    btnStart.textContent = t.running ? "■ Detener" : "▶ Iniciar";
  }
  btnStart.classList.toggle("active-stop", t.running);

  $("btn-passthrough").classList.toggle("active", t.passthrough);
  $("btn-mute").classList.toggle("active-danger", t.muted);

  if (t.hardware) {
    state.hardware = t.hardware;
    const badge = $("badge-engine");
    if (badge) {
      badge.textContent = t.hardware.tier_label || "AUTO";
      badge.classList.toggle("mode-cpu", t.hardware.device_type === "cpu");
      badge.classList.toggle("mode-dml", t.hardware.device_type === "directml");
      badge.classList.toggle(
        "mode-fp32",
        t.hardware.device_type === "cuda" && !t.hardware.allow_fp16
      );
    }
    const hint = $("hw-profile-hint");
    if (hint) hint.textContent = t.hardware.description || "";
  }

  const devType = t.hardware?.device_type || "cpu";
  const isCpu = devType === "cpu";
  const isDml = devType === "directml";
  if (isDml) {
    const vramTxt = t.hw.vram_total_mb ? ` • ${Math.round(t.hw.vram_total_mb)} MB` : "";
    $("gpu-text").textContent = `${t.hw.gpu_name.replace("AMD ", "")}${vramTxt} • DirectML + CPU`;
  } else if (isCpu || !t.hw.vram_total_mb) {
    $("gpu-text").textContent = `${t.hw.gpu_name}`;
  } else {
    $("gpu-text").textContent = `${t.hw.gpu_name.replace("NVIDIA GeForce ", "")} • ${Math.round(t.hw.vram_used_mb)}/${Math.round(t.hw.vram_total_mb)} MB${t.hw.gpu_temp_c ? ` • ${t.hw.gpu_temp_c}°C` : ""}`;
  }
  const dotGpu = $("dot-gpu");
  if (dotGpu) {
    dotGpu.classList.toggle("dot-ok", !isCpu);
    dotGpu.classList.toggle("dot-warn", isCpu);
  }
  $("os-text").textContent = t.os_opt.eco_qos_disabled ? "EcoQoS OFF • High" : `Prioridad ${t.os_opt.priority_class}`;
  $("latency-text").textContent = t.running ? `${t.est_latency_ms} ms` : "-- ms";
  $("drops-text").textContent = t.auto_drops;

  $("in-db-val").textContent = `${t.input_db} dB`;
  $("out-db-val").textContent = `${t.output_db} dB`;
  $("in-meter").style.width = `${dbToPercent(t.input_db)}%`;
  $("out-meter").style.width = `${dbToPercent(t.output_db)}%`;

  const gateEl = $("gate-badge");
  if (!t.running) {
    gateEl.textContent = "MOTOR DETENIDO";
    gateEl.classList.remove("active");
  } else if (t.passthrough) {
    gateEl.textContent = "MODO: VOZ ORIGINAL";
    gateEl.classList.add("active");
  } else if (t.timings.skipped_gate) {
    gateEl.textContent = "GATE: SILENCIO (0% GPU)";
    gateEl.classList.remove("active");
  } else {
    gateEl.textContent = isDml ? "PROCESANDO (DIRECTML + CPU)" : isCpu ? "PROCESANDO EN CPU" : "PROCESANDO EN GPU";
    gateEl.classList.add("active");
  }

  $("infer-ms").textContent = `${t.timings.total_ms ?? 0} ms`;
  $("budget-pct").textContent = `${t.budget_pct}%`;
  $("buf-fill").textContent = `${t.in_buf_ms} / ${t.out_buf_ms} ms`;

  $("st-hubert").textContent = `${t.timings.hubert_ms ?? 0} ms`;
  $("st-pitch").textContent = `${t.timings.pitch_ms ?? 0} ms`;
  $("st-index").textContent = `${t.timings.index_ms ?? 0} ms`;
  $("st-rvc").textContent = `${t.timings.rvc_ms ?? 0} ms`;
  $("st-sola").textContent = `${t.timings.sola_ms ?? 0} ms`;

  drawSparkline(t.history_ms || [], t.block_ms || 160);

  if (state.config && t.active_slot_index !== state.config.current_slot_index) {
    state.config.current_slot_index = t.active_slot_index;
    const found = state.slots.find((s) => s.slot_index === t.active_slot_index);
    if (found) state.activeSlot = found;
    renderSlots();
    syncControlsFromState();
  }
}

function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
  ws.onmessage = (ev) => updateTelemetry(JSON.parse(ev.data));
  ws.onclose = () => setTimeout(connectWebSocket, 1200);
}

const sendConfig = debounce(async (updates) => {
  try {
    showError(null);
    const res = await api("/api/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(updates),
    });
    state.config = res.config;
    if (res.hardware) state.hardware = res.hardware;
  } catch (e) {
    showError(e.message);
  }
}, 140);

const sendSlotParams = debounce(async (updates) => {
  if (!state.activeSlot) return;
  try {
    const res = await api(`/api/slots/${state.activeSlot.slot_index}/params`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(updates),
    });
    state.activeSlot = res.slot;
    const idx = state.slots.findIndex((s) => s.slot_index === res.slot.slot_index);
    if (idx >= 0) state.slots[idx] = res.slot;
  } catch (e) {
    showError(e.message);
  }
}, 120);

function bindEvents() {
  $("btn-start").onclick = async () => {
    if (state.busy) return;
    const starting = !state.running;
    try {
      setBusy(true, starting ? "Iniciando..." : "Deteniendo...");
      showError(null);
      await api(starting ? "/api/engine/start" : "/api/engine/stop", { method: "POST" });
    } catch (e) {
      showError(e.message);
    } finally {
      setBusy(false);
      $("btn-start").textContent = state.running ? "■ Detener" : "▶ Iniciar";
    }
  };
  $("btn-passthrough").onclick = async () => {
    await api("/api/engine/passthrough", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: !state.passthrough }),
    });
  };
  $("btn-mute").onclick = async () => {
    await api("/api/engine/mute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: !state.muted }),
    });
  };
  let flushTimer = null;
  $("btn-flush").onclick = async () => {
    const btn = $("btn-flush");
    try {
      showError(null);
      btn.disabled = true;
      await api("/api/engine/flush", { method: "POST" });
      $("drops-text").textContent = "0";
      $("buf-fill").textContent = "0 / 0 ms";
      btn.textContent = "✓ Buffer limpio";
      btn.classList.add("flushed");
      clearTimeout(flushTimer);
      flushTimer = setTimeout(() => {
        btn.textContent = "Limpiar Buffer";
        btn.classList.remove("flushed");
      }, 1100);
    } catch (e) {
      showError(`Error limpiando buffer: ${e.message}`);
    } finally {
      btn.disabled = false;
    }
  };
  $("btn-reset-voice").onclick = async () => {
    try {
      showError(null);
      if (state.activeSlot) {
        const sRes = await api(`/api/slots/${state.activeSlot.slot_index}/params`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            protect_ratio: 0.33,
            rms_mix_rate: 1.0,
            formant_shift: 0.0,
          }),
        });
        state.activeSlot = sRes.slot;
      }
      const cRes = await api("/api/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          noise_gate_db: -40.0,
          input_gain_db: 0.0,
          output_gain_db: 0.0,
          enable_high_pass: true,
          enable_limiter: true,
          pitch_estimator: "rmvpe",
        }),
      });
      state.config = cRes.config;
      syncControlsFromState();
    } catch (e) {
      showError(e.message);
    }
  };
  $("model-search").oninput = renderSlots;
  $("btn-filter-fav").onclick = () => {
    state.onlyFavorites = !state.onlyFavorites;
    renderSlots();
  };
  $("btn-fav-active").onclick = () => {
    if (state.activeSlot) toggleFavorite(state.activeSlot.slot_index);
  };

  // Slot sliders
  $("rng-pitch").oninput = (e) => {
    const v = Number(e.target.value);
    $("val-pitch").textContent = `${v > 0 ? "+" : ""}${v} st`;
    sendSlotParams({ pitch_shift: v });
  };
  $("rng-index").oninput = (e) => {
    const v = Number(e.target.value);
    $("val-index").textContent = v.toFixed(2);
    sendSlotParams({ index_ratio: v });
  };
  $("rng-protect").oninput = (e) => {
    const v = Number(e.target.value);
    $("val-protect").textContent = v.toFixed(2);
    sendSlotParams({ protect_ratio: v });
  };
  $("rng-rms").oninput = (e) => {
    const v = Number(e.target.value);
    $("val-rms").textContent = v.toFixed(2);
    sendSlotParams({ rms_mix_rate: v });
  };
  $("rng-formant").oninput = (e) => {
    const v = Number(e.target.value);
    $("val-formant").textContent = `${v.toFixed(1)} st`;
    sendSlotParams({ formant_shift: v });
  };

  // Config sliders
  $("rng-gate").oninput = (e) => {
    const v = Number(e.target.value);
    $("val-gate").textContent = `${v} dB`;
    $("gate-marker").style.left = `${dbToPercent(v)}%`;
    sendConfig({ noise_gate_db: v });
  };
  $("rng-ingain").oninput = (e) => {
    const v = Number(e.target.value);
    $("val-ingain").textContent = `${v} dB`;
    sendConfig({ input_gain_db: v });
  };
  $("rng-outgain").oninput = (e) => {
    const v = Number(e.target.value);
    $("val-outgain").textContent = `${v} dB`;
    sendConfig({ output_gain_db: v });
  };
  $("sel-pitch-engine").onchange = (e) => sendConfig({ pitch_estimator: e.target.value });
  if ($("sel-compute-mode")) {
    $("sel-compute-mode").onchange = async (e) => {
      if (state.busy) return;
      const mode = e.target.value;
      const payload = { compute_mode: mode };
      if (mode === "cpu") {
        Object.assign(payload, {
          block_time: 0.28,
          extra_time: 0.25,
          crossfade_time: 0.03,
          sola_search_time: 0.008,
          max_queue_blocks: 1.6,
          max_output_blocks: 2.5,
          pitch_estimator: "fcpe",
        });
      } else if (state.config && state.config.block_time >= 0.28 && state.config.extra_time <= 0.25) {
        Object.assign(payload, {
          block_time: 0.16,
          extra_time: 0.65,
          crossfade_time: 0.04,
          sola_search_time: 0.012,
          max_queue_blocks: 1.5,
          max_output_blocks: 2.3,
          pitch_estimator: "rmvpe",
        });
      }
      try {
        setBusy(true, "Cambiando motor...");
        showError(null);
        const res = await api("/api/config", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        state.config = res.config;
        if (res.hardware) state.hardware = res.hardware;
        syncControlsFromState();
      } catch (err) {
        showError(err.message);
      } finally {
        setBusy(false);
        $("btn-start").textContent = state.running ? "■ Detener" : "▶ Iniciar";
      }
    };
  }
  if ($("chk-cpu-skip-idx")) {
    $("chk-cpu-skip-idx").onchange = (e) => sendConfig({ cpu_skip_index: e.target.checked });
  }
  $("chk-hp").onchange = (e) => sendConfig({ enable_high_pass: e.target.checked });
  $("chk-limiter").onchange = (e) => sendConfig({ enable_limiter: e.target.checked });

  $("rng-block").oninput = (e) => {
    const ms = Number(e.target.value);
    $("val-block").textContent = `${ms} ms`;
    sendConfig({ block_time: ms / 1000 });
  };
  $("rng-extra").oninput = (e) => {
    const ms = Number(e.target.value);
    $("val-extra").textContent = `${ms} ms`;
    sendConfig({ extra_time: ms / 1000 });
  };
  $("rng-crossfade").oninput = (e) => {
    const ms = Number(e.target.value);
    $("val-crossfade").textContent = `${ms} ms`;
    sendConfig({ crossfade_time: ms / 1000 });
  };
  $("rng-ceiling").oninput = (e) => {
    const v = Number(e.target.value);
    $("val-ceiling").textContent = `${v.toFixed(1)}x`;
    sendConfig({ max_queue_blocks: v, max_output_blocks: Math.max(2.2, v + 0.7) });
  };

  $("sel-host-api").onchange = async (e) => {
    state.config.host_api_preference = e.target.value;
    const matched = populateDevices();
    if (matched) {
      state.config.input_device_name = matched.inMatched;
      state.config.output_device_name = matched.outMatched;
      state.config.monitor_device_name = matched.monMatched;
      await sendConfig({
        host_api_preference: e.target.value,
        input_device_name: matched.inMatched,
        output_device_name: matched.outMatched,
        monitor_device_name: matched.monMatched,
      });
    } else {
      await sendConfig({ host_api_preference: e.target.value });
    }
  };
  $("sel-input-dev").onchange = (e) => sendConfig({ input_device_name: e.target.value });
  $("sel-output-dev").onchange = (e) => sendConfig({ output_device_name: e.target.value });
  $("sel-monitor-dev").onchange = (e) => sendConfig({ monitor_device_name: e.target.value });
  $("btn-refresh-dev").onclick = async () => {
    state.devices = await api("/api/devices");
    populateDevices();
  };

  // Upload modal
  $("btn-open-upload").onclick = () => $("upload-modal").classList.remove("hidden");
  $("btn-cancel-upload").onclick = () => $("upload-modal").classList.add("hidden");
  $("upload-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      showError(null);
      const fd = new FormData(e.target);
      const res = await api("/api/slots/upload", { method: "POST", body: fd });
      $("upload-modal").classList.add("hidden");
      e.target.reset();
      const slotsData = await api("/api/slots");
      state.slots = slotsData.slots;
      renderSlots();
      if (res.slot) await selectSlot(res.slot.slot_index);
    } catch (err) {
      showError(err.message);
    }
  };
}

async function init() {
  bindEvents();
  const [st, devs, sl] = await Promise.all([
    api("/api/state"),
    api("/api/devices"),
    api("/api/slots"),
  ]);
  state.config = st.config;
  state.activeSlot = st.active_slot;
  state.presets = st.presets;
  state.hardware = st.hardware || null;
  state.devices = devs;
  state.slots = sl.slots;

  renderPresets();
  renderSlots();
  const matched = populateDevices();
  if (matched) {
    const devUpdates = {};
    if (!state.config.input_device_name && matched.inMatched) {
      devUpdates.input_device_name = matched.inMatched;
    }
    if (!state.config.output_device_name && matched.outMatched) {
      devUpdates.output_device_name = matched.outMatched;
    }
    if (Object.keys(devUpdates).length > 0) {
      const res = await api("/api/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(devUpdates),
      });
      state.config = res.config;
    }
  }
  syncControlsFromState();
  updateTelemetry(st.telemetry);
  connectWebSocket();
}

init().catch((e) => showError(`Error inicializando UI: ${e.message}`));
