// RoadGuard-AI dashboard controller

let currentConfig = {};
let calibMode = "zone"; // "zone" | "line" | "stop"
let zonePoints = [];
let linePoints = [];
let stopPoints = [];
let canvas, ctx, bgImage;

// --- Tabs ---
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "calibrate") initCalibration();
    if (btn.dataset.tab === "events") refreshEvents();
    if (btn.dataset.tab === "analytics") refreshAnalytics();
  });
});

// --- API helpers ---
async function fetchJSON(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

async function loadConfig() {
  currentConfig = await fetchJSON("/api/config");
  zonePoints = currentConfig.restricted_zone_points.map((p) => [...p]);
  linePoints = currentConfig.counting_line.map((p) => [...p]);
  stopPoints = (currentConfig.stop_line || []).map((p) => [...p]);
  document.getElementById("input-video-source").value = currentConfig.video_source;
  document.getElementById("input-confidence").value = currentConfig.confidence_threshold;
  document.getElementById("conf-value").textContent = currentConfig.confidence_threshold.toFixed(2);
    document.getElementById("m-model").textContent = currentConfig.model_weights;
  const signalEl = document.getElementById("input-signal");
  if (signalEl && currentConfig.traffic_signal) signalEl.value = currentConfig.traffic_signal;
}

// --- Alerts ---
async function refreshAlerts() {
  try {
    const alerts = await fetchJSON("/alerts");
    const container = document.getElementById("alerts-list");
    if (!alerts.length) {
      container.innerHTML = '<p class="hint">No alerts yet. Objects entering the red zone or crossing the orange line will appear here.</p>';
      return;
    }
    container.innerHTML = alerts.slice().reverse().map((a) => `
      <div class="alert-item ${a.type}">
        <div class="type">${a.type.replace("_", " ")}</div>
        <div class="meta">Track #${a.track_id ?? "-"} · ${a.zone || a.line || ""} · ${a.timestamp}</div>
      </div>
    `).join("");
  } catch (e) {
    console.error(e);
  }
}

document.getElementById("btn-clear-alerts").addEventListener("click", async () => {
  await fetchJSON("/api/alerts/clear", { method: "POST" });
  refreshAlerts();
});

// --- Metrics & health ---
async function refreshMetrics() {
  try {
    const [metrics, health] = await Promise.all([
      fetchJSON("/metrics"),
      fetchJSON("/health"),
    ]);
    document.getElementById("fps-pill").textContent = `FPS: ${metrics.fps}`;
    document.getElementById("alert-pill").textContent = `Alerts: ${metrics.total_alerts}`;
    document.getElementById("m-fps").textContent = metrics.fps;
    document.getElementById("m-frames").textContent = metrics.total_frames;
    document.getElementById("m-intrusion").textContent = metrics.intrusion_alerts;
    document.getElementById("m-crossing").textContent = metrics.line_crossing_alerts;
    document.getElementById("m-uptime").textContent = metrics.uptime_seconds;
    const lat = document.getElementById("m-latency");
    if (lat) lat.textContent = metrics.avg_latency_ms ?? "—";
    const ch = document.getElementById("m-cam-health");
    if (ch && metrics.camera_health) {
      const first = Object.values(metrics.camera_health)[0];
      ch.textContent = first ? first.status : "—";
    }
    document.getElementById("health-json").textContent = JSON.stringify(health, null, 2);
    const camHealthEl = document.getElementById("camera-health-json");
    if (camHealthEl) {
      const cid = currentConfig.camera_id || "CAM01";
      try {
        const chJson = await fetchJSON(`/cameras/${encodeURIComponent(cid)}/health`);
        camHealthEl.textContent = JSON.stringify(chJson, null, 2);
      } catch (err) {
        camHealthEl.textContent = JSON.stringify(metrics.camera_health || {}, null, 2);
      }
    }
    const pill = document.getElementById("health-pill");
    pill.textContent = health.status === "ok" ? "Online" : "Degraded";
    pill.className = `pill ${health.status === "ok" ? "pill-ok" : "pill-warn"}`;
  } catch (e) {
    document.getElementById("health-pill").textContent = "Offline";
    document.getElementById("health-pill").className = "pill pill-warn";
  }
}

// --- Settings ---
document.getElementById("btn-use-demo").addEventListener("click", () => {
  document.getElementById("input-video-source").value = "8698-213454544.mp4";
});
document.getElementById("btn-use-webcam").addEventListener("click", () => {
  document.getElementById("input-video-source").value = "0";
});
document.getElementById("btn-apply-source").addEventListener("click", async () => {
  const video_source = document.getElementById("input-video-source").value.trim();
  await fetchJSON("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ video_source }),
  });
  restartStream();
  await loadConfig();
});

document.getElementById("btn-upload-video").addEventListener("click", async () => {
  const fileInput = document.getElementById("input-video-upload");
  if (!fileInput.files.length) {
    alert("Please select a video file first.");
    return;
  }
  const file = fileInput.files[0];
  const btn = document.getElementById("btn-upload-video");
  const originalText = btn.textContent;
  btn.textContent = "Uploading...";
  btn.disabled = true;

  try {
    const formData = new FormData();
    formData.append("file", file);
    const res = await fetch("/api/upload_video", {
      method: "POST",
      body: formData,
    });
    if (!res.ok) throw new Error(await res.text());
    
    await loadConfig();
    restartStream();
    // Switch to monitor tab
    document.querySelector('[data-tab="monitor"]').click();
  } catch (err) {
    alert("Upload failed: " + err.message);
  } finally {
    btn.textContent = originalText;
    btn.disabled = false;
    fileInput.value = "";
  }
});
document.getElementById("input-confidence").addEventListener("input", (e) => {
  document.getElementById("conf-value").textContent = parseFloat(e.target.value).toFixed(2);
});
document.getElementById("btn-apply-confidence").addEventListener("click", async () => {
  const confidence_threshold = parseFloat(document.getElementById("input-confidence").value);
  await fetchJSON("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ confidence_threshold }),
  });
  await loadConfig();
});

document.getElementById("btn-apply-signal").addEventListener("click", async () => {
  const traffic_signal = document.getElementById("input-signal").value;
  await fetchJSON("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ traffic_signal }),
  });
  await loadConfig();
});

function restartStream() {
  const img = document.getElementById("live-feed");
  img.src = `/video_feed?ts=${Date.now()}`;
}

document.getElementById("btn-restart-stream").addEventListener("click", restartStream);

// --- Calibration canvas ---
async function initCalibration() {
  canvas = document.getElementById("calibration-canvas");
  ctx = canvas.getContext("2d");
  bgImage = new Image();
  bgImage.src = `/api/sample-frame?ts=${Date.now()}`;
  await new Promise((resolve) => { bgImage.onload = resolve; });
  canvas.width = bgImage.width;
  canvas.height = bgImage.height;
  drawCalibration();
  canvas.onclick = onCanvasClick;
}

function drawCalibration() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(bgImage, 0, 0);

  if (zonePoints.length >= 2) {
    ctx.beginPath();
    ctx.moveTo(zonePoints[0][0], zonePoints[0][1]);
    zonePoints.slice(1).forEach((p) => ctx.lineTo(p[0], p[1]));
    if (zonePoints.length >= 3) ctx.closePath();
    ctx.fillStyle = "rgba(239, 68, 68, 0.3)";
    ctx.fill();
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 3;
    ctx.stroke();
  }

  if (linePoints.length === 2) {
    ctx.beginPath();
    ctx.moveTo(linePoints[0][0], linePoints[0][1]);
    ctx.lineTo(linePoints[1][0], linePoints[1][1]);
    ctx.strokeStyle = "#ff7800";
    ctx.lineWidth = 3;
    ctx.stroke();
  }

  if (stopPoints.length === 2) {
    ctx.beginPath();
    ctx.moveTo(stopPoints[0][0], stopPoints[0][1]);
    ctx.lineTo(stopPoints[1][0], stopPoints[1][1]);
    ctx.strokeStyle = "#00c8ff";
    ctx.lineWidth = 3;
    ctx.stroke();
  }

  const dots = [
    ...zonePoints.map((p) => ({ p, c: "#ef4444" })),
    ...linePoints.map((p) => ({ p, c: "#ff7800" })),
    ...stopPoints.map((p) => ({ p, c: "#00c8ff" })),
  ];
  dots.forEach(({ p, c }) => {
    ctx.beginPath();
    ctx.arc(p[0], p[1], 6, 0, Math.PI * 2);
    ctx.fillStyle = c;
    ctx.fill();
  });

  document.getElementById("calibration-json").textContent = JSON.stringify({
    restricted_zone_points: zonePoints,
    counting_line: linePoints,
    stop_line: stopPoints,
  }, null, 2);
}

function onCanvasClick(e) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const x = Math.round((e.clientX - rect.left) * scaleX);
  const y = Math.round((e.clientY - rect.top) * scaleY);

  if (calibMode === "zone") {
    zonePoints.push([x, y]);
  } else if (calibMode === "stop") {
    if (stopPoints.length >= 2) stopPoints = [];
    stopPoints.push([x, y]);
  } else {
    if (linePoints.length >= 2) linePoints = [];
    linePoints.push([x, y]);
  }
  drawCalibration();
}

document.getElementById("btn-mode-zone").addEventListener("click", () => {
  calibMode = "zone";
  document.getElementById("btn-mode-zone").classList.add("btn-primary");
  document.getElementById("btn-mode-line").classList.remove("btn-primary");
  const stopBtn = document.getElementById("btn-mode-stop");
  if (stopBtn) stopBtn.classList.remove("btn-primary");
});
document.getElementById("btn-mode-line").addEventListener("click", () => {
  calibMode = "line";
  document.getElementById("btn-mode-line").classList.add("btn-primary");
  document.getElementById("btn-mode-zone").classList.remove("btn-primary");
  const stopBtn = document.getElementById("btn-mode-stop");
  if (stopBtn) stopBtn.classList.remove("btn-primary");
});
const btnStop = document.getElementById("btn-mode-stop");
if (btnStop) {
  btnStop.addEventListener("click", () => {
    calibMode = "stop";
    btnStop.classList.add("btn-primary");
    document.getElementById("btn-mode-zone").classList.remove("btn-primary");
    document.getElementById("btn-mode-line").classList.remove("btn-primary");
  });
}
document.getElementById("btn-undo-point").addEventListener("click", () => {
  if (calibMode === "zone" && zonePoints.length) zonePoints.pop();
  else if (calibMode === "line" && linePoints.length) linePoints.pop();
  else if (calibMode === "stop" && stopPoints.length) stopPoints.pop();
  drawCalibration();
});
document.getElementById("btn-save-calibration").addEventListener("click", async () => {
  if (zonePoints.length < 3) return alert("Zone needs at least 3 points");
  if (linePoints.length !== 2) return alert("Line needs exactly 2 points");
  const payload = {
    restricted_zone_points: zonePoints,
    counting_line: linePoints,
  };
  if (stopPoints.length === 2) payload.stop_line = stopPoints;
  await fetchJSON("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  restartStream();
  alert("Calibration saved and applied!");
});

function isoFromLocal(value) {
  if (!value) return undefined;
  return new Date(value).toISOString();
}

async function refreshEvents() {
  const params = new URLSearchParams();
  const type = document.getElementById("filter-type").value;
  const review = document.getElementById("filter-review").value;
  const camera = document.getElementById("filter-camera").value.trim();
  const conf = document.getElementById("filter-conf").value;
  const since = document.getElementById("filter-since").value;
  const until = document.getElementById("filter-until").value;
  if (type) params.set("event_type", type);
  if (review) params.set("review_status", review);
  if (camera) params.set("camera_id", camera);
  if (conf) params.set("min_confidence", conf);
  if (since) params.set("since", isoFromLocal(since));
  if (until) params.set("until", isoFromLocal(until));
  const events = await fetchJSON(`/events?${params.toString()}`);
  const table = document.getElementById("events-table");
  if (!events.length) {
    table.innerHTML = '<p class="hint">No events match the current filters.</p>';
    return;
  }
  table.innerHTML = events.map((e) => `
    <div class="event-row" data-id="${e.id}">
      <div class="type">${e.event_type} · ${e.pipeline_status} / ${e.review_status}</div>
      <div class="meta">#${e.id} · ${e.camera_id} · track ${e.track_id ?? "-"} · conf ${e.confidence ?? "-"} · ${e.timestamp}</div>
    </div>
  `).join("");
  table.querySelectorAll(".event-row").forEach((row) => {
    row.addEventListener("click", () => showEventDetail(Number(row.dataset.id)));
  });
}

async function showEventDetail(eventId) {
  document.querySelectorAll(".event-row").forEach((r) => {
    r.classList.toggle("active", Number(r.dataset.id) === eventId);
  });
  const e = await fetchJSON(`/events/${eventId}`);
  const evidence = e.evidence_path
    ? `<img src="/api/evidence/${e.id}" alt="event evidence" />`
    : "<p class=\"hint\">No evidence image for this event.</p>";
  const scores = e.component_scores
    ? `<pre class="code-block">${JSON.stringify(e.component_scores, null, 2)}</pre>`
    : "<p class=\"hint\">No component scores.</p>";
  const traj = e.metadata && e.metadata.trajectory
    ? `<pre class="code-block">${JSON.stringify(e.metadata.trajectory, null, 2)}</pre>`
    : "<p class=\"hint\">No trajectory stored.</p>";
  document.getElementById("event-detail").innerHTML = `
    ${evidence}
    <p><strong>${e.event_type}</strong> · pipeline ${e.pipeline_status} · review ${e.review_status}</p>
    <p class="hint">Camera ${e.camera_id} · track ${e.track_id ?? "-"} · class ${e.vehicle_class ?? "-"} · ${e.timestamp}</p>
    <p>Plate: ${e.plate || "—"} ${e.plate_raw ? `(raw: ${e.plate_raw})` : ""}</p>
    <p>Confidence: ${e.confidence ?? "—"} ${e.suppression_reason ? `· suppressed: ${e.suppression_reason}` : ""}</p>
    <h3>Confidence breakdown</h3>
    ${scores}
    <h3>Trajectory</h3>
    ${traj}
    <pre class="code-block">${JSON.stringify(e.metadata || {}, null, 2)}</pre>
    <div class="btn-row">
      <button class="btn btn-success" data-review="CONFIRMED">Confirm</button>
      <button class="btn" data-review="REVIEW_REQUIRED">Needs review</button>
      <button class="btn btn-ghost" data-review="REJECTED">Reject</button>
    </div>
    <label class="field"><span>Review reason</span><input id="review-reason" type="text" placeholder="optional" /></label>
  `;
  document.querySelectorAll("#event-detail [data-review]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const reason = document.getElementById("review-reason").value.trim();
      await fetchJSON(`/events/${eventId}/review`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ review_status: btn.dataset.review, reason: reason || null }),
      });
      await refreshEvents();
      await showEventDetail(eventId);
    });
  });
}

async function refreshAnalytics() {
  const [summary, timeline] = await Promise.all([
    fetchJSON("/analytics/summary"),
    fetchJSON("/analytics/timeline"),
  ]);
  document.getElementById("a-total").textContent = summary.total_events;
  document.getElementById("a-vehicles").textContent = summary.vehicle_observations;
  document.getElementById("a-anpr").textContent = summary.anpr_observations;
  document.getElementById("a-conf").textContent = summary.avg_confirmed_confidence ?? "—";
  document.getElementById("a-fps").textContent = summary.fps ?? "—";
  document.getElementById("a-lat").textContent = summary.avg_latency_ms ?? "—";
  document.getElementById("a-by-type").textContent = JSON.stringify(summary.events_by_type || {}, null, 2);
  const tl = document.getElementById("a-timeline");
  tl.innerHTML = (timeline || []).slice().reverse().map((e) => `
    <div class="alert-item">
      <div class="type">${e.event_type}</div>
      <div class="meta">${e.camera_id} · track ${e.track_id ?? "-"} · ${e.timestamp} · ${e.pipeline_status}</div>
    </div>
  `).join("") || '<p class="hint">No timeline rows yet.</p>';
}

document.getElementById("btn-apply-filters").addEventListener("click", refreshEvents);

// --- Init ---
loadConfig();
refreshAlerts();
refreshMetrics();
setInterval(refreshAlerts, 2000);
setInterval(refreshMetrics, 3000);
