import { useEffect, useState } from 'react'
import {
  Camera,
  ShieldAlert,
  FlaskConical,
  Settings,
  RefreshCw,
  Wifi,
  CheckCircle2,
  AlertTriangle,
  Grid,
  Maximize2,
  SlidersHorizontal,
  Plus,
  Trash2,
} from 'lucide-react'

const TABS = [
  { id: 'live', label: 'Live Cameras', icon: Camera },
  { id: 'events', label: 'Violations & Evidence', icon: ShieldAlert },
  { id: 'inspect', label: 'AI Inspection Lab', icon: FlaskConical },
  { id: 'settings', label: 'Model & Settings', icon: Settings },
]

const PPE_OPTIONS = ['Helmet', 'Safety jacket', 'Safety shoes', 'Gloves', 'Goggles', 'Face mask']

export default function App() {
  const [tab, setTab] = useState('live')
  const [backendOnline, setBackendOnline] = useState(true)
  const [health, setHealth] = useState(null)
  const [cameras, setCameras] = useState([])
  const [stats, setStats] = useState(null)
  const [events, setEvents] = useState([])

  // Grid vs Single camera view state
  const [gridCols, setGridCols] = useState(1) // Default to single camera view; supports 1, 2, 4, 8
  const [selectedCamId, setSelectedCamId] = useState(null)
  const [singleStreamOnly, setSingleStreamOnly] = useState(true)
  const [streamKey, setStreamKey] = useState(0)
  const [signalInfo, setSignalInfo] = useState(null)

  // Customize / Add Camera modal state
  const [editingCam, setEditingCam] = useState(null)
  const [isNewCam, setIsNewCam] = useState(false)

  // Inspection Lab state
  const [inspectFile, setInspectFile] = useState(null)
  const [inspectResult, setInspectResult] = useState(null)
  const [inspectLoading, setInspectLoading] = useState(false)

  // Settings state
  const [confidence, setConfidence] = useState(0.25)
  const [savingSettings, setSavingSettings] = useState(false)

  async function refreshAll() {
    try {
      const [hRes, cRes, sRes, eRes] = await Promise.all([
        fetch('/api/health'),
        fetch('/api/cameras'),
        fetch('/api/stats'),
        fetch('/api/events?limit=30'),
      ])
      setBackendOnline(hRes.ok)
      if (hRes.ok) {
        const h = await hRes.json()
        setHealth(h)
        if (typeof h.confidence === 'number') setConfidence(h.confidence)
      }
      if (cRes.ok) {
        const c = await cRes.json()
        const list = Array.isArray(c) ? c : c.cameras || []
        setCameras(list)
        setSelectedCamId((prev) => prev || (list.length > 0 ? list[0].id : null))
      }
      if (sRes.ok) setStats(await sRes.json())
      if (eRes.ok) {
        const e = await eRes.json()
        setEvents(Array.isArray(e) ? e : e.events || [])
      }
    } catch {
      setBackendOnline(false)
    }
  }

  useEffect(() => {
    refreshAll()
  }, [])

  useEffect(() => {
    if (!backendOnline) return
    const timer = setInterval(refreshAll, 5000)
    return () => clearInterval(timer)
  }, [backendOnline])

  async function testSignal(cameraId) {
    const res = await fetch(`/api/cameras/${cameraId}/signal`)
    setSignalInfo(await res.json())
  }

  async function toggleCamera(cam) {
    await fetch(`/api/cameras/${cam.id}/toggle`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: !cam.enabled }),
    })
    await refreshAll()
  }

  async function openSingleCamera(camId) {
    const prevId = selectedCamId
    setSelectedCamId(camId)
    setGridCols(1)
    setSignalInfo(null)
    if (singleStreamOnly && prevId && prevId !== camId) {
      const prevCam = cameras.find((c) => c.id === prevId)
      if (prevCam && prevCam.enabled) {
        await fetch(`/api/cameras/${prevId}/toggle`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled: false }),
        })
      }
    }
    const target = cameras.find((c) => c.id === camId)
    if (target && !target.enabled) {
      await fetch(`/api/cameras/${camId}/toggle`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: true }),
      })
    }
    await refreshAll()
  }

  function stepCamera(delta) {
    if (cameras.length === 0) return
    const idx = cameras.findIndex((c) => c.id === selectedCamId)
    const nextIdx = idx === -1 ? 0 : (idx + delta + cameras.length) % cameras.length
    openSingleCamera(cameras[nextIdx].id)
  }

  function openEditModal(cam) {
    setIsNewCam(false)
    setEditingCam({
      id: cam.id,
      name: cam.name,
      location: cam.location,
      source: '',
      enabled: cam.enabled,
      required_ppe: cam.required_ppe || ['Helmet', 'Safety jacket', 'Safety shoes'],
    })
  }

  function openNewModal() {
    setIsNewCam(true)
    setEditingCam({
      id: `CAM-${String(cameras.length + 1).padStart(2, '0')}-LIVE`,
      name: 'New Plant Camera',
      location: 'Plant Zone',
      source: 'rtsp://admin:admin%40123@192.168.1.101:554/1/1',
      enabled: true,
      required_ppe: ['Helmet', 'Safety jacket', 'Safety shoes'],
    })
  }

  function togglePpeOption(item) {
    setEditingCam((prev) => {
      const exists = prev.required_ppe.includes(item)
      const next = exists
        ? prev.required_ppe.filter((x) => x !== item)
        : [...prev.required_ppe, item]
      return { ...prev, required_ppe: next.length ? next : ['Helmet'] }
    })
  }

  async function saveCamera(e) {
    e.preventDefault()
    if (!editingCam) return
    if (isNewCam) {
      await fetch('/api/cameras', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(editingCam),
      })
    } else {
      const payload = {
        name: editingCam.name,
        location: editingCam.location,
        enabled: editingCam.enabled,
        required_ppe: editingCam.required_ppe,
      }
      if (editingCam.source.trim()) payload.source = editingCam.source.trim()
      await fetch(`/api/cameras/${editingCam.id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
    }
    setEditingCam(null)
    await refreshAll()
  }

  async function deleteCamera(cameraId) {
    await fetch(`/api/cameras/${cameraId}`, { method: 'DELETE' })
    setEditingCam(null)
    if (selectedCamId === cameraId) setSelectedCamId(null)
    await refreshAll()
  }

  async function updateEventStatus(eventId, status) {
    await fetch(`/api/events/${eventId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status }),
    })
    await refreshAll()
  }

  async function handleInspect(e) {
    e.preventDefault()
    if (!inspectFile) return
    setInspectLoading(true)
    try {
      const fd = new FormData()
      fd.append('file', inspectFile)
      const res = await fetch('/api/test-image', { method: 'POST', body: fd })
      setInspectResult(await res.json())
    } finally {
      setInspectLoading(false)
    }
  }

  async function saveSettings() {
    setSavingSettings(true)
    try {
      await fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ confidence: Number(confidence) }),
      })
      await refreshAll()
    } finally {
      setSavingSettings(false)
    }
  }

  const displayedCameras =
    gridCols === 1
      ? cameras.filter((c) => c.id === selectedCamId).slice(0, 1)
      : cameras

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <h1>HINCOL AI</h1>
          <span>Smart PPE Monitor</span>
        </div>
        {TABS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            className={`nav-btn ${tab === id ? 'active' : ''}`}
            onClick={() => setTab(id)}
          >
            <Icon size={17} />
            {label}
          </button>
        ))}
      </aside>

      <main className="main">
        <div className="topbar">
          <h2>{TABS.find((t) => t.id === tab)?.label}</h2>
          <div className="row">
            <span className={`badge ${health?.model_ready ? 'ok' : 'warn'}`}>
              {health?.model_ready ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
              {health ? `${health.detector_mode} (conf ${health.confidence})` : 'Connecting...'}
            </span>
            <button className="btn" onClick={refreshAll}>
              <RefreshCw size={14} /> Refresh
            </button>
          </div>
        </div>

        {tab === 'live' && (
          <>
            <div className="grid-cards">
              <div className="card">
                <div className="card-label">Active Cameras</div>
                <div className="card-value">
                  {cameras.filter((c) => c.enabled).length} / {cameras.length}
                </div>
              </div>
              <div className="card">
                <div className="card-label">Total Violations</div>
                <div className="card-value">{stats?.total_violations ?? '—'}</div>
              </div>
              <div className="card">
                <div className="card-label">Open Incidents</div>
                <div className="card-value">{stats?.open_violations ?? '—'}</div>
              </div>
              <div className="card">
                <div className="card-label">View Mode</div>
                <div className="card-value">{gridCols === 1 ? 'Single' : `${gridCols}×${gridCols}`}</div>
              </div>
            </div>

            <div className="toolbar">
              <div className="row">
                {gridCols === 1 && cameras.length > 0 && (
                  <>
                    <button className="btn" onClick={() => stepCamera(-1)}>
                      ← Prev
                    </button>
                    <select
                      value={selectedCamId || ''}
                      onChange={(e) => openSingleCamera(e.target.value)}
                    >
                      {cameras.map((c, i) => (
                        <option key={c.id} value={c.id}>
                          #{i + 1} {c.name} ({c.status || 'WAIT'})
                        </option>
                      ))}
                    </select>
                    <button className="btn primary" onClick={() => stepCamera(1)}>
                      Next →
                    </button>
                  </>
                )}

                <span style={{ fontSize: '0.84rem', color: 'var(--muted)', marginLeft: 6 }}>
                  <Grid size={14} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                  View:
                </span>
                {[
                  { cols: 1, label: 'Single' },
                  { cols: 2, label: '2×2' },
                  { cols: 4, label: '4×4' },
                  { cols: 8, label: '8×8' },
                ].map((opt) => (
                  <button
                    key={opt.cols}
                    className={`btn ${gridCols === opt.cols ? 'primary' : ''}`}
                    onClick={() => setGridCols(opt.cols)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              <div className="row">
                {gridCols === 1 && (
                  <button
                    className={`btn ${singleStreamOnly ? 'primary' : ''}`}
                    onClick={() => setSingleStreamOnly((v) => !v)}
                    title="Automatically stop previous camera when switching so only 1 stream runs"
                  >
                    {singleStreamOnly ? '1-Stream Mode: ON' : '1-Stream Mode: OFF'}
                  </button>
                )}
                <button className="btn" onClick={() => setStreamKey((k) => k + 1)}>
                  <RefreshCw size={14} /> Reconnect
                </button>
                <button className="btn primary" onClick={openNewModal}>
                  <Plus size={14} /> Add Camera
                </button>
              </div>
            </div>

            {gridCols === 1 && cameras.length > 0 && (
              <div className="row" style={{ marginBottom: 14, gap: 6 }}>
                {cameras.map((c, i) => (
                  <button
                    key={c.id}
                    className={`chip ${c.id === selectedCamId ? 'selected' : ''}`}
                    onClick={() => openSingleCamera(c.id)}
                    title={`${c.name} (${c.status})`}
                  >
                    CH-{i + 1} {c.signal_ok ? '●' : ''}
                  </button>
                ))}
              </div>
            )}

            {signalInfo && gridCols === 1 && (
              <div className="card" style={{ marginBottom: 12, fontSize: '0.85rem' }}>
                Signal Check ({signalInfo.camera_id}):{' '}
                {signalInfo.ok
                  ? `Connected (${signalInfo.resolution}, ${signalInfo.latency_ms} ms)`
                  : `Error: ${signalInfo.error}`}
              </div>
            )}

            <div className={`cam-grid cols-${gridCols}`}>
              {displayedCameras.map((cam) => (
                <div className="cam-tile" key={cam.id}>
                  <div className="cam-tile-head">
                    <span className="cam-tile-title" title={`${cam.name} (${cam.id})`}>
                      {cam.name}
                    </span>
                    <span className={`badge ${cam.signal_ok ? 'ok' : 'err'}`}>
                      {cam.status || 'WAIT'}
                    </span>
                  </div>

                  <div
                    className="cam-tile-video"
                    onClick={() => (gridCols !== 1 ? openSingleCamera(cam.id) : null)}
                    title={gridCols !== 1 ? 'Click for Single Camera View' : undefined}
                  >
                    {cam.enabled ? (
                      <img
                        key={`${cam.id}-${streamKey}`}
                        src={`/api/stream/${cam.id}`}
                        alt={cam.name}
                      />
                    ) : (
                      <span style={{ color: 'var(--muted)', fontSize: '0.8rem' }}>Disabled</span>
                    )}
                  </div>

                  <div className="cam-tile-foot">
                    <span>
                      {cam.fps ?? 0} FPS • {cam.resolution || '—'}
                    </span>
                    <div className="row" style={{ gap: 4 }}>
                      {gridCols !== 1 && (
                        <button
                          className="btn sm"
                          onClick={() => openSingleCamera(cam.id)}
                          title="Single Camera View"
                        >
                          <Maximize2 size={12} />
                        </button>
                      )}
                      {gridCols === 1 && (
                        <button className="btn sm" onClick={() => testSignal(cam.id)}>
                          <Wifi size={12} /> Signal
                        </button>
                      )}
                      <button className="btn sm" onClick={() => openEditModal(cam)} title="Customize Camera">
                        <SlidersHorizontal size={12} /> Edit
                      </button>
                      <button className="btn sm" onClick={() => toggleCamera(cam)}>
                        {cam.enabled ? 'Off' : 'On'}
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </>
        )}

        {tab === 'events' && (
          <div className="events-grid">
            {events.length === 0 && <div className="card">No PPE violation events logged yet.</div>}
            {events.map((ev) => (
              <div className="event-card" key={ev.id}>
                {ev.evidence_url && <img src={ev.evidence_url} alt={`Violation ${ev.id}`} />}
                <div className="event-body">
                  <div className="row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
                    <strong>{ev.camera_name || ev.camera_id}</strong>
                    <span className={`badge ${ev.status === 'RESOLVED' ? 'ok' : 'warn'}`}>
                      {ev.status}
                    </span>
                  </div>
                  <div style={{ color: 'var(--muted)', marginBottom: 8 }}>
                    Violation: {ev.violation} ({Math.round((ev.confidence || 0) * 100)}%)
                  </div>
                  <div className="row">
                    {ev.status !== 'ACKNOWLEDGED' && (
                      <button className="btn" onClick={() => updateEventStatus(ev.id, 'ACKNOWLEDGED')}>
                        Acknowledge
                      </button>
                    )}
                    {ev.status !== 'RESOLVED' && (
                      <button className="btn primary" onClick={() => updateEventStatus(ev.id, 'RESOLVED')}>
                        Resolve
                      </button>
                    )}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

        {tab === 'inspect' && (
          <div className="card">
            <h3 style={{ marginBottom: 12 }}>Test Image with PPE Model</h3>
            <form onSubmit={handleInspect} className="row" style={{ marginBottom: 16 }}>
              <input
                type="file"
                accept="image/*"
                onChange={(e) => setInspectFile(e.target.files?.[0] || null)}
              />
              <button className="btn primary" type="submit" disabled={!inspectFile || inspectLoading}>
                {inspectLoading ? 'Running...' : 'Run Detection'}
              </button>
            </form>
            {inspectResult && (
              <div>
                <p style={{ marginBottom: 10 }}>
                  Mode: <strong>{inspectResult.mode}</strong> | Detections:{' '}
                  <strong>{inspectResult.detections?.length ?? 0}</strong>
                </p>
                {inspectResult.annotated_image_b64 && (
                  <img
                    src={`data:image/jpeg;base64,${inspectResult.annotated_image_b64}`}
                    alt="Annotated detection"
                    style={{ maxWidth: '100%', borderRadius: 8 }}
                  />
                )}
              </div>
            )}
          </div>
        )}

        {tab === 'settings' && (
          <div className="card" style={{ maxWidth: 460 }}>
            <h3 style={{ marginBottom: 14 }}>Model Configuration</h3>
            <div style={{ marginBottom: 14 }}>
              <label style={{ display: 'block', marginBottom: 6, fontSize: '0.85rem', color: 'var(--muted)' }}>
                Confidence Threshold (0.10 - 0.95)
              </label>
              <input
                type="number"
                step="0.05"
                min="0.1"
                max="0.95"
                value={confidence}
                onChange={(e) => setConfidence(e.target.value)}
              />
            </div>
            <button className="btn primary" onClick={saveSettings} disabled={savingSettings}>
              {savingSettings ? 'Saving...' : 'Save Settings'}
            </button>
          </div>
        )}
      </main>

      {editingCam && (
        <div className="modal-backdrop" onClick={() => setEditingCam(null)}>
          <form className="modal" onClick={(e) => e.stopPropagation()} onSubmit={saveCamera}>
            <h3>{isNewCam ? 'Add Camera' : `Customize ${editingCam.id}`}</h3>

            {isNewCam && (
              <div className="field">
                <label>Camera ID</label>
                <input
                  required
                  value={editingCam.id}
                  onChange={(e) => setEditingCam({ ...editingCam, id: e.target.value })}
                />
              </div>
            )}

            <div className="field">
              <label>Camera Name</label>
              <input
                required
                value={editingCam.name}
                onChange={(e) => setEditingCam({ ...editingCam, name: e.target.value })}
              />
            </div>

            <div className="field">
              <label>Location / Zone</label>
              <input
                value={editingCam.location}
                onChange={(e) => setEditingCam({ ...editingCam, location: e.target.value })}
              />
            </div>

            <div className="field">
              <label>
                RTSP / Source URL {isNewCam ? '' : '(leave blank to keep existing)'}
              </label>
              <input
                required={isNewCam}
                placeholder={isNewCam ? 'rtsp://...' : 'Keep current RTSP URL'}
                value={editingCam.source}
                onChange={(e) => setEditingCam({ ...editingCam, source: e.target.value })}
              />
            </div>

            <div className="field">
              <label>Required PPE</label>
              <div className="ppe-chips">
                {PPE_OPTIONS.map((item) => (
                  <button
                    type="button"
                    key={item}
                    className={`chip ${editingCam.required_ppe.includes(item) ? 'selected' : ''}`}
                    onClick={() => togglePpeOption(item)}
                  >
                    {item}
                  </button>
                ))}
              </div>
            </div>

            <div className="row" style={{ justifyContent: 'space-between', marginTop: 6 }}>
              {!isNewCam ? (
                <button
                  type="button"
                  className="btn danger"
                  onClick={() => deleteCamera(editingCam.id)}
                >
                  <Trash2 size={14} /> Delete
                </button>
              ) : (
                <span />
              )}
              <div className="row">
                <button type="button" className="btn" onClick={() => setEditingCam(null)}>
                  Cancel
                </button>
                <button type="submit" className="btn primary">
                  Save
                </button>
              </div>
            </div>
          </form>
        </div>
      )}
    </div>
  )
}
