let currentView = 'overview';
let cachedCameras = [];
let cachedEvents = [];
let cachedHealth = null;
let activeStreamCamId = null;

const VIEW_META = {
  overview: ['SAFETY OPERATIONS / OVERVIEW', 'Workplace Safety Dashboard', 'Centralized PPE monitoring across factory camera zones.'],
  cameras: ['SURVEILLANCE / CAMERAS', 'Live Camera Monitoring', 'Manage RTSP feeds, USB webcams, video files, and demo streams.'],
  alerts: ['INCIDENT MANAGEMENT', 'Violations & Evidence Log', 'Filter alerts, inspect captured snapshots, and record safety actions.'],
  lab: ['OFFLINE MEDIA TESTING', 'AI Inspection Lab', 'Upload images or video clips to inspect PPE compliance on demand.'],
  settings: ['SYSTEM CONFIGURATION', 'AI Model & Runtime Settings', 'Tune confidence thresholds, demo fallback, and reload YOLOv8 weights.'],
};

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  setTimeout(() => el.classList.remove('show'), 2600);
}

function switchView(view) {
  currentView = view;
  document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.view === view);
  });
  document.querySelectorAll('.view').forEach(sec => {
    sec.classList.toggle('active', sec.id === `view-${view}`);
  });
  const [eyebrow, title, sub] = VIEW_META[view] || VIEW_META.overview;
  document.getElementById('pageEyebrow').textContent = eyebrow;
  document.getElementById('pageTitle').textContent = title;
  document.getElementById('pageSubtitle').textContent = sub;

  if (view === 'lab') loadSamples();
  if (view === 'alerts') loadEvents();
}

document.querySelectorAll('.nav-btn').forEach(btn => {
  btn.addEventListener('click', () => switchView(btn.dataset.view));
});

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      msg = data.detail || msg;
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

function renderBanner(health) {
  const banner = document.getElementById('modeBanner');
  const badge = document.getElementById('modeBadge');
  badge.textContent = health.detector_mode;
  badge.className = 'mode-badge';

  if (health.model_ready) {
    badge.classList.add('yolo');
    banner.className = 'banner success';
    banner.innerHTML = `<b>YOLOv8 PPE Model Active.</b> Loaded weights from <code>${esc(health.model_path)}</code> (confidence ≥ ${health.confidence}).`;
  } else if (health.allow_demo_detector) {
    banner.className = 'banner warning';
    banner.innerHTML = `<b>Demo Simulation Mode Active.</b> No trained weights found at <code>${esc(health.model_path)}</code>. Synthetic demo feeds and OpenCV preview detections are clearly tagged <code>DEMO_SIMULATION</code> for local testing.`;
  } else {
    badge.classList.add('off');
    banner.className = 'banner danger';
    banner.innerHTML = `<b>AI Model Not Configured.</b> Add trained weights at <code>${esc(health.model_path)}</code> or enable Demo Simulation in Settings.`;
  }
}

function statusClassName(status) {
  if (status === 'ONLINE') return 'online';
  if (status === 'OFFLINE') return 'offline';
  if (status === 'DISABLED') return 'disabled';
  return '';
}

function retryStreamImage(img, camId) {
  if (!img || img.dataset.retrying === '1') return;
  img.dataset.retrying = '1';
  img.style.opacity = '0.45';
  setTimeout(() => {
    if (!document.body.contains(img)) return;
    img.dataset.retrying = '0';
    img.style.opacity = '1';
    img.src = `/api/stream/${encodeURIComponent(camId)}?t=${Date.now()}`;
  }, 2500);
}

function renderCameraSignalMeta(c) {
  const resText = c.resolution ? `<span>${esc(c.resolution)}</span>` : '';
  const detBadge = c.enabled && c.status === 'ONLINE'
    ? (c.violation_count > 0
      ? `<span class="cam-det-badge alert">${c.violation_count} Violation(s) · ${c.person_count || 0} Worker(s)</span>`
      : `<span class="cam-det-badge">Compliant · ${c.person_count || 0} Worker(s)</span>`)
    : '';
  return `${detBadge}${resText}`;
}

function createCameraCardEl(c, compact = false) {
  const el = document.createElement('article');
  el.className = 'camera';
  el.dataset.camId = c.id;
  el.dataset.enabled = c.enabled ? '1' : '0';
  const statusClass = statusClassName(c.status);
  const ppeTags = (c.required_ppe || []).map(p => `<span class="ppe-pill">${esc(p)}</span>`).join('');
  el.innerHTML = `
      <div class="camera-media">
        ${c.enabled
          ? `<img src="/api/stream/${encodeURIComponent(c.id)}" alt="Camera ${esc(c.id)}" onerror="retryStreamImage(this, '${esc(c.id)}')"><span class="cam-fps">${c.fps ? c.fps + ' FPS' : esc(c.status)}</span>`
          : `<div class="camera-disabled">CAMERA DISABLED</div>`}
      </div>
      <div class="camera-info">
        <div class="cam-top-row">
          <b class="cam-name">${esc(c.name)}</b>
          <span class="cam-status ${statusClass}">${esc(c.status)}</span>
        </div>
        <p class="cam-sub">${esc(c.id)} · ${esc(c.location)} · ${esc(c.source_type)}</p>
        <div class="cam-signal-meta">${renderCameraSignalMeta(c)}</div>
        <p class="cam-error" style="${c.last_error ? '' : 'display:none'}">${esc(c.last_error || '')}</p>
        ${compact ? '' : `<div class="cam-ppe-tags">${ppeTags}</div>`}
        ${compact ? '' : `
          <div class="cam-actions">
            <button class="btn btn-sm btn-secondary cam-toggle-btn" onclick="toggleCamera('${esc(c.id)}', ${!c.enabled})">${c.enabled ? 'Disable' : 'Enable'}</button>
            <button class="btn btn-sm btn-secondary" onclick="testCameraSignal('${esc(c.id)}')">Test Signal</button>
            <button class="btn btn-sm btn-secondary" onclick="editCamera('${esc(c.id)}')">Edit</button>
            <button class="btn btn-sm btn-danger-outline" onclick="deleteCamera('${esc(c.id)}')">Delete</button>
          </div>`}
      </div>`;
  const mediaEl = el.querySelector('.camera-media');
  mediaEl.onclick = () => {
    const latest = cachedCameras.find(x => x.id === c.id) || c;
    if (latest.enabled) openStreamModal(latest.id, latest.name);
  };
  return el;
}

function updateCameraCardEl(el, c, compact = false) {
  const prevEnabled = el.dataset.enabled === '1';
  const curEnabled = Boolean(c.enabled);
  if (prevEnabled !== curEnabled) {
    el.dataset.enabled = curEnabled ? '1' : '0';
    const mediaEl = el.querySelector('.camera-media');
    mediaEl.innerHTML = curEnabled
      ? `<img src="/api/stream/${encodeURIComponent(c.id)}?t=${Date.now()}" alt="Camera ${esc(c.id)}" onerror="retryStreamImage(this, '${esc(c.id)}')"><span class="cam-fps">${c.fps ? c.fps + ' FPS' : esc(c.status)}</span>`
      : `<div class="camera-disabled">CAMERA DISABLED</div>`;
  } else if (curEnabled) {
    const fpsEl = el.querySelector('.cam-fps');
    if (fpsEl) fpsEl.textContent = c.fps ? `${c.fps} FPS` : c.status;
  }

  const nameEl = el.querySelector('.cam-name');
  if (nameEl) nameEl.textContent = c.name;
  const statusEl = el.querySelector('.cam-status');
  if (statusEl) {
    statusEl.className = `cam-status ${statusClassName(c.status)}`;
    statusEl.textContent = c.status;
  }
  const subEl = el.querySelector('.cam-sub');
  if (subEl) subEl.textContent = `${c.id} · ${c.location} · ${c.source_type}`;

  const sigMeta = el.querySelector('.cam-signal-meta');
  if (sigMeta) sigMeta.innerHTML = renderCameraSignalMeta(c);

  const errEl = el.querySelector('.cam-error');
  if (errEl) {
    errEl.style.display = c.last_error ? 'block' : 'none';
    errEl.textContent = c.last_error || '';
  }

  if (!compact) {
    const tagsEl = el.querySelector('.cam-ppe-tags');
    if (tagsEl) {
      tagsEl.innerHTML = (c.required_ppe || []).map(p => `<span class="ppe-pill">${esc(p)}</span>`).join('');
    }
    const toggleBtn = el.querySelector('.cam-toggle-btn');
    if (toggleBtn) {
      toggleBtn.textContent = curEnabled ? 'Disable' : 'Enable';
      toggleBtn.setAttribute('onclick', `toggleCamera('${esc(c.id)}', ${!curEnabled})`);
    }
  }
}

function syncCameraGrid(containerId, cams, compact, emptyHtml) {
  const container = document.getElementById(containerId);
  if (!cams.length) {
    container.innerHTML = emptyHtml;
    return;
  }
  const existing = new Map(
    Array.from(container.querySelectorAll('.camera[data-cam-id]')).map(el => [el.dataset.camId, el])
  );
  const desiredIds = cams.map(c => c.id);
  const existingIds = Array.from(existing.keys());
  const sameOrder = desiredIds.length === existingIds.length && desiredIds.every((id, i) => id === existingIds[i]);

  if (sameOrder) {
    cams.forEach(c => updateCameraCardEl(existing.get(c.id), c, compact));
    return;
  }

  const fragment = document.createDocumentFragment();
  cams.forEach(c => {
    const card = existing.get(c.id);
    if (card) {
      updateCameraCardEl(card, c, compact);
      fragment.appendChild(card);
    } else {
      fragment.appendChild(createCameraCardEl(c, compact));
    }
  });
  container.innerHTML = '';
  container.appendChild(fragment);
}

function renderAnalytics(stats) {
  const byTypeEl = document.getElementById('chartByType');
  const entries = Object.entries(stats.by_type || {});
  if (!entries.length) {
    byTypeEl.innerHTML = '<div class="empty-inline">No violation data recorded yet.</div>';
  } else {
    const maxVal = Math.max(...entries.map(([, v]) => v), 1);
    byTypeEl.innerHTML = entries.map(([label, count]) => `
      <div class="bar-row">
        <span>${esc(label)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round((count / maxVal) * 100)}%"></div></div>
        <b>${count}</b>
      </div>`).join('');
  }

  const trendEl = document.getElementById('chartHourly');
  const trend = stats.hourly_trend || [];
  if (!trend.length) {
    trendEl.innerHTML = '<div class="empty-inline">Waiting for hourly trend data…</div>';
    return;
  }
  const maxT = Math.max(...trend.map(t => t.count), 1);
  const w = 520, h = 140, padB = 22, padT = 14;
  const barW = Math.floor((w - 20) / trend.length) - 6;
  const bars = trend.map((pt, i) => {
    const x = 10 + i * ((w - 20) / trend.length);
    const bh = Math.max(3, Math.round((pt.count / maxT) * (h - padB - padT)));
    const y = h - padB - bh;
    return `
      <rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="4" fill="${pt.count > 0 ? '#ed7b25' : '#e2e8f0'}"></rect>
      <text x="${x + barW / 2}" y="${h - 6}" font-size="9" text-anchor="middle" fill="#6c798d">${pt.hour.slice(0, 2)}</text>`;
  }).join('');
  trendEl.innerHTML = `<svg viewBox="0 0 ${w} ${h}" class="trend-svg">${bars}</svg>`;
}

function renderEventRow(e, includeAction = true) {
  const thumb = e.evidence_url
    ? `<img class="thumb" src="${esc(e.evidence_url)}" alt="Evidence" onclick="openEventModal(${e.id})">`
    : '<span class="muted">—</span>';
  const modeLabel = e.detection_mode === 'DEMO_SIMULATION' ? 'DEMO' : 'YOLO';
  return `
    <tr>
      ${includeAction ? `<td>#${e.id}</td>` : ''}
      <td>${new Date(e.created_at).toLocaleString()}</td>
      <td><b>${esc(e.camera_name)}</b><br><small class="muted">${esc(e.camera_id)}</small></td>
      <td><span class="tag">${esc(e.violation)}</span></td>
      <td>${Math.round(e.confidence * 100)}%</td>
      <td><span class="mode-chip">${modeLabel}</span></td>
      <td><span class="status-tag ${esc(e.status || 'OPEN')}">${esc(e.status || 'OPEN')}</span></td>
      <td>${thumb}</td>
      ${includeAction ? `<td><button class="btn btn-sm btn-secondary" onclick="openEventModal(${e.id})">Review</button></td>` : ''}
    </tr>`;
}

async function refreshDashboard() {
  try {
    const [cams, stats, events, health] = await Promise.all([
      apiJson('/api/cameras'),
      apiJson('/api/stats'),
      apiJson('/api/events?limit=10'),
      apiJson('/api/health'),
    ]);
    cachedCameras = cams;
    cachedHealth = health;
    if (currentView === 'overview') cachedEvents = events;

    renderBanner(health);
    document.getElementById('kpiTotalCams').textContent = cams.length;
    document.getElementById('kpiOnlineCams').textContent = health.online_cameras;
    document.getElementById('kpiOpenViolations').textContent = stats.open_violations;
    document.getElementById('kpiTotalViolations').textContent = `${stats.total_violations} total (${stats.resolved_violations} resolved)`;
    document.getElementById('kpiEngineStatus').textContent = health.detector_mode;
    document.getElementById('kpiConfidence').textContent = `Confidence ≥ ${health.confidence} · Skip ${health.frame_skip}`;

    renderAnalytics(stats);

    const enabledCams = cams.filter(c => c.enabled);
    const overviewCams = (enabledCams.length ? enabledCams : cams).slice(0, 3);
    syncCameraGrid('overviewCameraGrid', overviewCams, true, '<div class="empty">No cameras configured.</div>');
    syncCameraGrid('cameraGrid', cams, false, '<div class="empty">No cameras configured. Click "+ Add Camera" to get started.</div>');

    if (activeStreamCamId) {
      const liveCam = cams.find(c => c.id === activeStreamCamId);
      if (liveCam) updateStreamModalMeta(liveCam);
    }

    document.getElementById('overviewEventRows').innerHTML =
      events.slice(0, 6).map(e => renderEventRow(e, false)).join('') ||
      '<tr><td colspan="7">No events recorded yet.</td></tr>';

    // Populate camera filter dropdown
    const camSel = document.getElementById('filterCamera');
    const prevVal = camSel.value;
    camSel.innerHTML = '<option value="">All Cameras</option>' +
      cams.map(c => `<option value="${esc(c.id)}">${esc(c.id)} · ${esc(c.name)}</option>`).join('');
    camSel.value = prevVal;

    syncSettingsForm(health);
  } catch (err) {
    console.error(err);
  }
}

async function loadEvents() {
  const params = new URLSearchParams({ limit: '150' });
  const search = document.getElementById('filterSearch').value.trim();
  const cameraId = document.getElementById('filterCamera').value;
  const violation = document.getElementById('filterViolation').value;
  const status = document.getElementById('filterStatus').value;
  if (search) params.set('search', search);
  if (cameraId) params.set('camera_id', cameraId);
  if (violation) params.set('violation', violation);
  if (status) params.set('status', status);

  const csvParams = new URLSearchParams();
  if (cameraId) csvParams.set('camera_id', cameraId);
  if (violation) csvParams.set('violation', violation);
  if (status) csvParams.set('status', status);
  document.getElementById('filteredCsvLink').href = `/api/report.csv?${csvParams.toString()}`;

  const rows = await apiJson(`/api/events?${params.toString()}`);
  cachedEvents = rows;
  document.getElementById('eventRows').innerHTML =
    rows.map(e => renderEventRow(e, true)).join('') ||
    '<tr><td colspan="9">No matching violation events found.</td></tr>';
}

/* Camera CRUD */
function openCameraModal(existing = null) {
  document.getElementById('camEditMode').value = existing ? 'edit' : 'create';
  document.getElementById('cameraModalTitle').textContent = existing ? `Edit ${existing.id}` : 'Add Camera';
  const idInput = document.getElementById('camId');
  idInput.value = existing ? existing.id : '';
  idInput.readOnly = Boolean(existing);
  document.getElementById('camName').value = existing ? existing.name : '';
  document.getElementById('camLocation').value = existing ? existing.location : '';
  document.getElementById('camSource').value = existing ? existing.source : '';
  document.getElementById('camEnabled').checked = existing ? existing.enabled : true;

  const req = new Set(existing ? (existing.required_ppe || []) : ['Helmet', 'Safety jacket', 'Safety shoes']);
  document.querySelectorAll('#camPpeChecks input[type=checkbox]').forEach(cb => {
    cb.checked = req.has(cb.value);
  });
  document.getElementById('cameraModal').classList.add('open');
}

function editCamera(camId) {
  const cam = cachedCameras.find(c => c.id === camId);
  if (cam) openCameraModal(cam);
}

function setSourcePreset(val) {
  document.getElementById('camSource').value = val;
}

async function submitCameraForm(ev) {
  ev.preventDefault();
  const mode = document.getElementById('camEditMode').value;
  const id = document.getElementById('camId').value.trim();
  const required_ppe = Array.from(document.querySelectorAll('#camPpeChecks input:checked')).map(c => c.value);
  const body = {
    id,
    name: document.getElementById('camName').value.trim(),
    location: document.getElementById('camLocation').value.trim(),
    source: document.getElementById('camSource').value.trim(),
    enabled: document.getElementById('camEnabled').checked,
    required_ppe,
  };
  try {
    if (mode === 'create') {
      await apiJson('/api/cameras', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      showToast(`Added camera ${id}`);
    } else {
      await apiJson(`/api/cameras/${encodeURIComponent(id)}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      showToast(`Updated camera ${id}`);
    }
    closeModal('cameraModal');
    refreshDashboard();
  } catch (err) {
    alert(err.message);
  }
}

async function toggleCamera(camId, enabled) {
  try {
    await apiJson(`/api/cameras/${encodeURIComponent(camId)}/toggle`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled }),
    });
    showToast(`${camId} ${enabled ? 'enabled' : 'disabled'}`);
    refreshDashboard();
  } catch (err) {
    alert(err.message);
  }
}

async function testCameraSignal(camId) {
  showToast(`Testing signal for ${camId}…`);
  try {
    const res = await apiJson(`/api/cameras/${encodeURIComponent(camId)}/test`, { method: 'POST' });
    if (res.ok) {
      showToast(`${camId} signal OK (${res.resolution}, ${res.transport}, ${res.latency_ms}ms)`);
    } else {
      showToast(`${camId} signal failed: ${res.error || 'No frames'}`);
    }
    refreshDashboard();
  } catch (err) {
    alert(err.message);
  }
}

async function deleteCamera(camId) {
  if (!confirm(`Delete camera ${camId}?`)) return;
  try {
    await apiJson(`/api/cameras/${encodeURIComponent(camId)}`, { method: 'DELETE' });
    showToast(`Deleted camera ${camId}`);
    refreshDashboard();
  } catch (err) {
    alert(err.message);
  }
}

/* Event Review */
function openEventModal(eventId) {
  const ev = cachedEvents.find(e => e.id === eventId);
  if (!ev) return;
  document.getElementById('eventModalTitle').textContent = `Event #${ev.id} · ${ev.violation}`;
  document.getElementById('reviewEventId').value = ev.id;
  document.getElementById('reviewStatus').value = ev.status || 'OPEN';
  document.getElementById('reviewBy').value = ev.acknowledged_by || '';
  document.getElementById('reviewNotes').value = ev.notes || '';
  const img = document.getElementById('eventEvidenceImg');
  img.style.display = ev.evidence_url ? 'block' : 'none';
  img.src = ev.evidence_url || '';
  document.getElementById('eventMeta').innerHTML = `
    <div><b>Camera:</b> ${esc(ev.camera_name)} (${esc(ev.camera_id)})</div>
    <div><b>Confidence:</b> ${Math.round(ev.confidence * 100)}% · <b>Mode:</b> ${esc(ev.detection_mode)}</div>
    <div><b>Recorded:</b> ${new Date(ev.created_at).toLocaleString()}</div>`;
  document.getElementById('eventModal').classList.add('open');
}

async function submitEventReview(ev) {
  ev.preventDefault();
  const id = document.getElementById('reviewEventId').value;
  try {
    await apiJson(`/api/events/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        status: document.getElementById('reviewStatus').value,
        acknowledged_by: document.getElementById('reviewBy').value.trim() || null,
        notes: document.getElementById('reviewNotes').value.trim() || null,
      }),
    });
    closeModal('eventModal');
    showToast(`Event #${id} updated`);
    loadEvents();
    refreshDashboard();
  } catch (err) {
    alert(err.message);
  }
}

async function clearDemoEvents() {
  if (!confirm('Delete all events recorded in DEMO_SIMULATION mode?')) return;
  const res = await apiJson('/api/events/clear?detection_mode=DEMO_SIMULATION', { method: 'POST' });
  showToast(`Cleared ${res.cleared} demo event(s)`);
  loadEvents();
  refreshDashboard();
}

/* Stream Modal */
function updateStreamModalMeta(cam) {
  const meta = document.getElementById('streamModalMeta');
  if (!meta) return;
  meta.innerHTML = `
    <div><b>Status:</b> ${esc(cam.status)} · <b>FPS:</b> ${cam.fps || 0} · <b>Resolution:</b> ${esc(cam.resolution || '—')}</div>
    <div><b>Workers:</b> ${cam.person_count || 0} · <b>Active Violations:</b> ${cam.violation_count || 0} · <b>Mode:</b> ${esc(cam.detection_mode)}</div>
    ${cam.last_error ? `<div style="color:#c93b2b"><b>Signal Error:</b> ${esc(cam.last_error)}</div>` : ''}`;
}

function openStreamModal(camId, camName) {
  activeStreamCamId = camId;
  document.getElementById('streamModalTitle').textContent = `${camName} (${camId})`;
  document.getElementById('streamModalImg').src = `/api/stream/${encodeURIComponent(camId)}?t=${Date.now()}`;
  const liveCam = cachedCameras.find(c => c.id === camId);
  if (liveCam) updateStreamModalMeta(liveCam);
  document.getElementById('streamModal').classList.add('open');
}

function closeStreamModal() {
  activeStreamCamId = null;
  document.getElementById('streamModalImg').src = '';
  closeModal('streamModal');
}

function closeModal(id) {
  document.getElementById(id).classList.remove('open');
}

/* AI Inspection Lab */
async function loadSamples() {
  const wrap = document.getElementById('sampleChips');
  try {
    const items = await apiJson('/api/samples');
    if (!items.length) {
      wrap.innerHTML = '<span class="muted">No sample files in data/samples/. Run <code>scripts/generate_demo_media.py</code>.</span>';
      return;
    }
    wrap.innerHTML = items.map(item =>
      `<button type="button" class="chip-btn" onclick="runSampleFile('${esc(item.name)}', '${esc(item.kind)}')">${item.kind === 'video' ? '🎬' : '🖼'} ${esc(item.name)}</button>`
    ).join('');
  } catch {
    wrap.innerHTML = '<span class="muted">Could not load sample list.</span>';
  }
}

async function runSampleFile(filename, kind) {
  const res = await fetch(`/api/samples/${encodeURIComponent(filename)}`);
  const blob = await res.blob();
  const file = new File([blob], filename, { type: kind === 'video' ? 'video/mp4' : 'image/jpeg' });
  await inspectFile(file, kind);
}

async function runLabUpload() {
  const input = document.getElementById('labFileInput');
  if (!input.files.length) {
    alert('Please choose an image or video file first.');
    return;
  }
  const file = input.files[0];
  const isVideo = /\.(mp4|avi|mov|mkv)$/i.test(file.name);
  await inspectFile(file, isVideo ? 'video' : 'image');
}

async function inspectFile(file, kind) {
  const btn = document.getElementById('labRunBtn');
  const logViolations = document.getElementById('labLogCheckbox').checked;
  const summaryEl = document.getElementById('labResultSummary');
  const previewEl = document.getElementById('labPreviewArea');
  const detWrap = document.getElementById('labDetectionsWrap');
  const detBody = document.getElementById('labDetectionsBody');

  btn.disabled = true;
  btn.textContent = 'Running inspection…';
  summaryEl.textContent = `Inspecting ${file.name}…`;

  try {
    const form = new FormData();
    form.append('file', file);
    const endpoint = kind === 'video'
      ? `/api/test-video?log_violations=${logViolations}`
      : `/api/test-image?log_violations=${logViolations}`;
    const data = await apiJson(endpoint, { method: 'POST', body: form });

    if (kind === 'image') {
      const s = data.summary;
      summaryEl.innerHTML = `<b>Mode:</b> ${esc(data.mode)} · <b>Workers:</b> ${s.person_count} · <b>Violations:</b> ${s.violation_count} · <b>Compliance:</b> ${s.compliance_rate !== null ? s.compliance_rate + '%' : 'N/A'}`;
      previewEl.innerHTML = `<img src="data:image/jpeg;base64,${data.image_base64}" alt="Annotated result">`;
      detWrap.style.display = 'block';
      detBody.innerHTML = data.detections.map(d => `
        <tr>
          <td>${esc(d.class)}</td>
          <td>${d.violation ? `<span class="tag">${esc(d.violation)}</span>` : 'Compliant / Context'}</td>
          <td>${Math.round(d.confidence * 100)}%</td>
          <td><code>${JSON.stringify(d.bbox || [])}</code></td>
        </tr>`).join('') || '<tr><td colspan="4">No detections above confidence threshold.</td></tr>';
    } else {
      summaryEl.innerHTML = `<b>${esc(data.filename)}</b> · Sampled ${data.sampled_count} frames @ ${data.fps} FPS · <b>Mode:</b> ${esc(data.mode)} · <b>Violations:</b> ${esc(JSON.stringify(data.violation_counts))}`;
      previewEl.innerHTML = `<div class="video-frames-grid">` + data.frames.map(f => `
        <div class="video-frame-card">
          <img src="data:image/jpeg;base64,${f.image_base64}" alt="Frame ${f.frame_index}">
          <small>t=${f.timestamp_sec}s · Violations: ${f.summary.violation_count}</small>
        </div>`).join('') + `</div>`;
      detWrap.style.display = 'none';
    }
    if (logViolations) refreshDashboard();
  } catch (err) {
    summaryEl.innerHTML = `<span style="color:#c93b2b">${esc(err.message)}</span>`;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Run PPE Inspection';
  }
}

/* Settings */
let settingsSynced = false;
function syncSettingsForm(health) {
  if (!settingsSynced) {
    document.getElementById('settingConfidence').value = health.confidence;
    document.getElementById('confDisplay').textContent = Number(health.confidence).toFixed(2);
    document.getElementById('settingFrameSkip').value = health.frame_skip;
    document.getElementById('settingCooldown').value = health.cooldown_seconds;
    document.getElementById('settingRtspTransport').value = health.rtsp_transport || 'udp';
    document.getElementById('settingAllowDemo').checked = health.allow_demo_detector;
    settingsSynced = true;
  }
  document.getElementById('modelStatusDetails').innerHTML = `
    <div><b>Model Path:</b> <code>${esc(health.model_path)}</code></div>
    <div><b>Weights Loaded:</b> ${health.model_ready ? 'Yes (YOLOv8)' : 'No (using Demo fallback if enabled)'}</div>
    <div><b>Uptime:</b> ${health.uptime_seconds ?? 0}s · <b>RTSP Transport:</b> ${esc((health.rtsp_transport || 'udp').toUpperCase())}</div>
    <div><b>Supported PPE Classes:</b> ${health.supported_ppe.join(', ')}</div>`;
}

async function saveSettings(ev) {
  ev.preventDefault();
  try {
    const payload = {
      confidence: Number(document.getElementById('settingConfidence').value),
      frame_skip: Number(document.getElementById('settingFrameSkip').value),
      cooldown_seconds: Number(document.getElementById('settingCooldown').value),
      rtsp_transport: document.getElementById('settingRtspTransport').value,
      allow_demo_detector: document.getElementById('settingAllowDemo').checked,
    };
    await apiJson('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    settingsSynced = false;
    showToast('Runtime settings updated');
    refreshDashboard();
  } catch (err) {
    alert(err.message);
  }
}

async function reloadModel() {
  try {
    const res = await apiJson('/api/model/reload', { method: 'POST' });
    showToast(res.loaded ? 'Loaded models/ppe_best.pt' : 'Model file not found; keeping current mode');
    settingsSynced = false;
    refreshDashboard();
  } catch (err) {
    alert(err.message);
  }
}

refreshDashboard();
setInterval(refreshDashboard, 5000);
