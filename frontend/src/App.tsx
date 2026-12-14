import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  FileImage,
  HelpCircle,
  Leaf,
  Loader2,
  RotateCcw,
  Upload,
  XCircle,
} from 'lucide-react'
import { AdvisoryPanel } from './components/AdvisoryPanel'
import { HistoryPanel } from './components/HistoryPanel'
import { VideoReplayPanel } from './components/VideoReplayPanel'
import type { EvaluationData, InspectionHistoryItem, ModelInfo, PredictionResult } from './types'

function formatPct(val: number | null | undefined): string {
  if (val === null || val === undefined) return '—'
  return `${(val * 100).toFixed(1)}%`
}

function formatBytes(bytes: number | null | undefined): string {
  if (!bytes) return '—'
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export default function App() {
  const [mode, setMode] = useState<'image' | 'video'>('image')
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null)
  const [evaluation, setEvaluation] = useState<EvaluationData | null>(null)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [history, setHistory] = useState<InspectionHistoryItem[]>([])
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [dragging, setDragging] = useState(false)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const cameraInputRef = useRef<HTMLInputElement>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    fetch('/api/v1/model-info')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setModelInfo(d))
      .catch(() => setModelInfo(null))

    fetch('/api/v1/evaluation')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setEvaluation(d))
      .catch(() => setEvaluation(null))
  }, [])

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  function handleSelectFile(file: File | undefined) {
    if (!file) return
    abortRef.current?.abort()
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
    setResult(null)
    setErrorMsg(null)
  }

  function onFileChange(e: ChangeEvent<HTMLInputElement>) {
    handleSelectFile(e.target.files?.[0])
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setDragging(false)
    handleSelectFile(e.dataTransfer.files?.[0])
  }

  function resetSpecimen() {
    abortRef.current?.abort()
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(null)
    setPreviewUrl(null)
    setResult(null)
    setErrorMsg(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
    if (cameraInputRef.current) cameraInputRef.current.value = ''
  }

  async function runInspection() {
    if (!selectedFile) return
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    const timeoutId = window.setTimeout(() => ctrl.abort(), 20_000)

    setLoading(true)
    setErrorMsg(null)
    try {
      const form = new FormData()
      form.append('image', selectedFile)
      const res = await fetch('/api/v1/predict', { method: 'POST', body: form, signal: ctrl.signal })
      const data = (await res.json()) as PredictionResult
      setResult(data)
      setHistory((prev) => [
        {
          id: `${Date.now()}-${Math.random().toString(16).slice(2, 6)}`,
          timestamp: new Date().toLocaleTimeString(),
          filename: selectedFile.name,
          result: data,
        },
        ...prev.slice(0, 19),
      ])
    } catch (err) {
      if ((err as Error).name === 'AbortError') {
        setErrorMsg('Request timed out or was cancelled.')
      } else {
        setErrorMsg('Unable to reach the LeafGuard API server. Verify the backend is running.')
      }
    } finally {
      window.clearTimeout(timeoutId)
      setLoading(false)
    }
  }

  function renderVerdictTone(res: PredictionResult): 'positive' | 'warning' | 'negative' {
    if (res.status === 'LEAF_DETECTED') return 'positive'
    if (res.status === 'UNCERTAIN') return 'warning'
    return 'negative'
  }

  function renderVerdictIcon(res: PredictionResult) {
    if (res.status === 'LEAF_DETECTED') return <CheckCircle2 size={18} strokeWidth={1.5} />
    if (res.status === 'UNCERTAIN') return <HelpCircle size={18} strokeWidth={1.5} />
    return <XCircle size={18} strokeWidth={1.5} />
  }

  const ctrlLeaf = evaluation?.controlled_test?.leaf_screening
  const ctrlDis = evaluation?.controlled_test?.disease_classification
  const fieldDis = evaluation?.field_test_plantdoc?.disease_classification

  return (
    <div>
      <header className="topbar">
        <div className="container topbar-inner">
          <a href="#top" className="brand">
            <Leaf size={18} strokeWidth={1.5} />
            <span>LeafGuard AI</span>
          </a>
          <nav className="nav-links" aria-label="Primary">
            <a href="#screening">Screening</a>
            <a href="#scope">Supported scope</a>
            <a href="#evaluation">Evaluation</a>
          </nav>
          <div className="status-inline">
            <span
              className={`status-dot ${modelInfo?.model_ready ? 'ready' : modelInfo ? 'error' : ''}`}
              aria-hidden="true"
            />
            <span>
              {modelInfo === null
                ? 'Connecting'
                : modelInfo.model_ready
                  ? 'Model ready'
                  : 'Model unavailable'}
            </span>
          </div>
        </div>
      </header>

      <main id="top" className="container">
        <section className="hero-header">
          <div className="section-index mono">01 / Screening</div>
          <h1>Single-leaf botanical screening and disease triage</h1>
          <p className="subtitle">
            Upload a photograph of one dominant leaf or replay recorded field/drone video. LeafGuard
            verifies botanical leaf presence first, rejects non-leaf objects, and screens 38 supported
            crop conditions with verified IPM guidance.
          </p>
          <div className="controls-row" style={{ marginTop: 16 }}>
            <button
              type="button"
              className={`btn ${mode === 'image' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setMode('image')}
            >
              Image &amp; camera
            </button>
            <button
              type="button"
              className={`btn ${mode === 'video' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setMode('video')}
            >
              Recorded video replay
            </button>
            <span className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Live drone stream: unavailable until P2 hardware verification
            </span>
          </div>
        </section>

        {mode === 'video' ? (
          <section id="screening">
            <VideoReplayPanel />
          </section>
        ) : (
          <section id="screening" className="bench-grid">
            <div className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Specimen input</h2>
                <span className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  JPEG, PNG, WebP · max 10 MB
                </span>
              </div>

              {!previewUrl ? (
                <div
                  className={`dropzone ${dragging ? 'dragging' : ''}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => fileInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click()
                  }}
                  onDragOver={(e) => {
                    e.preventDefault()
                    setDragging(true)
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={onDrop}
                >
                  <FileImage size={28} strokeWidth={1.5} style={{ color: 'var(--text-muted)', marginBottom: 12 }} />
                  <div style={{ fontWeight: 500, marginBottom: 4 }}>Drop a leaf image here or select a file</div>
                  <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
                    Whole-image classification · single dominant leaf recommended
                  </div>
                </div>
              ) : (
                <div className="preview-frame">
                  <img src={previewUrl} alt="Selected specimen preview" />
                </div>
              )}

              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={onFileChange}
                hidden
              />
              <input
                ref={cameraInputRef}
                type="file"
                accept="image/*"
                capture="environment"
                onChange={onFileChange}
                hidden
              />

              <div className="controls-row">
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!selectedFile || loading}
                  onClick={runInspection}
                >
                  {loading ? <Loader2 size={16} strokeWidth={1.5} /> : <Upload size={16} strokeWidth={1.5} />}
                  <span>{loading ? 'Analyzing specimen' : 'Analyze specimen'}</span>
                </button>

                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <FileImage size={16} strokeWidth={1.5} />
                  <span>Choose file</span>
                </button>

                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => cameraInputRef.current?.click()}
                >
                  <Camera size={16} strokeWidth={1.5} />
                  <span>Camera</span>
                </button>

                {selectedFile && (
                  <button type="button" className="btn btn-secondary" onClick={resetSpecimen}>
                    <RotateCcw size={16} strokeWidth={1.5} />
                    <span>Clear</span>
                  </button>
                )}
              </div>

              <p className="caption">
                Whole-image classifier: no bounding boxes or leaf counts are generated. Dry, yellow, or damaged
                leaves remain eligible for leaf detection.
              </p>
            </div>

            <div className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Inspection result</h2>
                {result && (
                  <span className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                    {result.inference_ms.toFixed(1)} ms
                  </span>
                )}
              </div>

              {errorMsg && (
                <div className="verdict-box negative">
                  <div className="verdict-title">
                    <AlertTriangle size={18} strokeWidth={1.5} />
                    <span>Request failed</span>
                  </div>
                  <p className="verdict-reason">{errorMsg}</p>
                </div>
              )}

              {!result && !errorMsg && (
                <div className="verdict-box">
                  <div className="verdict-title" style={{ color: 'var(--text-secondary)' }}>
                    <Leaf size={18} strokeWidth={1.5} />
                    <span>Awaiting specimen</span>
                  </div>
                  <p className="verdict-reason">
                    Select or drop an image and run analysis to view leaf gate screening, supported
                    disease classification, and verified agricultural guidance.
                  </p>
                </div>
              )}

              {result && (
                <>
                  <div className={`verdict-box ${renderVerdictTone(result)}`}>
                    <div className="verdict-row">
                      <div className="verdict-title">
                        {renderVerdictIcon(result)}
                        <span>{result.status.replace('_', ' ')}</span>
                      </div>
                      <span className="mono" style={{ fontSize: 13 }}>
                        Leaf score: {formatPct(result.leaf_score)}
                      </span>
                    </div>
                    <p className="verdict-reason">{result.reason}</p>
                  </div>

                  {result.status === 'LEAF_DETECTED' && (
                    <div className="disease-card">
                      <div className="verdict-row">
                        <span style={{ fontWeight: 500 }}>Disease triage</span>
                        <span className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                          {result.diagnosis_status}
                        </span>
                      </div>

                      {result.health_status && result.health_status !== 'NOT_APPLICABLE' && (
                        <div className="verdict-row" style={{ marginTop: 8 }}>
                          <span className="kv-label">Leaf health</span>
                          <span
                            className="mono"
                            style={{
                              fontSize: 12,
                              fontWeight: 600,
                              color:
                                result.health_status === 'HEALTHY'
                                  ? '#1f6b3b'
                                  : result.health_status === 'UNHEALTHY'
                                    ? '#9a3412'
                                    : 'var(--text-muted)',
                            }}
                          >
                            {result.health_status}
                            {result.health_score != null ? ` (${formatPct(result.health_score)})` : ''}
                          </span>
                        </div>
                      )}

                      {result.diagnosis_status === 'SUPPORTED' ? (
                        <>
                          <div className="disease-grid">
                            <div>
                              <div className="kv-label">Crop</div>
                              <div className="kv-value">{result.crop}</div>
                            </div>
                            <div>
                              <div className="kv-label">Condition</div>
                              <div className="kv-value">{result.disease}</div>
                            </div>
                          </div>
                          <div style={{ marginTop: 14 }}>
                            <div className="verdict-row">
                              <span className="kv-label">
                                {result.calibrated?.disease_temperature ? 'Calibrated score' : 'Model score'}
                              </span>
                              <span className="mono" style={{ fontSize: 13 }}>
                                {formatPct(result.disease_score)}
                              </span>
                            </div>
                            <div className="meter-track">
                              <div
                                className="meter-fill"
                                style={{ width: `${Math.round((result.disease_score ?? 0) * 100)}%` }}
                              />
                            </div>
                          </div>
                        </>
                      ) : (
                        <p className="verdict-reason" style={{ marginTop: 8 }}>
                          Diagnosis withheld ({result.diagnosis_status.toLowerCase()}). Unknown species or
                          low-margin predictions are not forced into supported classes.
                        </p>
                      )}
                    </div>
                  )}

                  {result.advisory && <AdvisoryPanel advisory={result.advisory} />}

                  {result.quality_warnings.length > 0 && (
                    <ul className="warning-list">
                      {result.quality_warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  )}

                  <div className="meta-table" style={{ marginTop: 16 }}>
                    <div>
                      <div className="kv-label">Model</div>
                      <div className="mono" style={{ fontSize: 12 }}>
                        {result.model_version}
                      </div>
                    </div>
                    <div>
                      <div className="kv-label">Gate calibration</div>
                      <div className="mono" style={{ fontSize: 12 }}>
                        {result.calibrated?.leaf_gate ? 'Calibrated' : 'Uncalibrated'}
                      </div>
                    </div>
                    <div>
                      <div className="kv-label">Latency</div>
                      <div className="mono" style={{ fontSize: 12 }}>
                        {result.inference_ms.toFixed(1)} ms
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          </section>
        )}

        <HistoryPanel items={history} onClear={() => setHistory([])} />

        <section id="scope" className="section-block">
          <div className="section-index mono">02 / Scope &amp; Architecture</div>
          <h2 className="section-heading">Supported crop and disease classes</h2>
          <div className="scope-grid">
            <div className="panel" style={{ maxHeight: 380, overflowY: 'auto' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Crop</th>
                    <th>Condition</th>
                    <th>Canonical ID</th>
                  </tr>
                </thead>
                <tbody>
                  {(modelInfo?.supported_classes ?? []).map((c) => (
                    <tr key={c.id}>
                      <td>{c.crop}</td>
                      <td>{c.disease}</td>
                      <td className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                        {c.canonical_label}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="panel">
              <h3 className="panel-title" style={{ marginBottom: 12 }}>
                Runtime specification
              </h3>
              <table className="data-table">
                <tbody>
                  <tr>
                    <td>Backbone</td>
                    <td className="num">{modelInfo?.backbone ?? 'mobilenet_v3_small'}</td>
                  </tr>
                  <tr>
                    <td>Artifact size</td>
                    <td className="num">{formatBytes(modelInfo?.artifact_bytes)}</td>
                  </tr>
                  <tr>
                    <td>Leaf reject / accept</td>
                    <td className="num">
                      {modelInfo?.thresholds?.leaf_gate
                        ? `${modelInfo.thresholds.leaf_gate.reject_threshold} / ${modelInfo.thresholds.leaf_gate.accept_threshold}`
                        : '—'}
                    </td>
                  </tr>
                  <tr>
                    <td>Disease confidence / margin</td>
                    <td className="num">
                      {modelInfo?.thresholds?.disease_gate
                        ? `${modelInfo.thresholds.disease_gate.min_confidence} / ${modelInfo.thresholds.disease_gate.min_margin}`
                        : '—'}
                    </td>
                  </tr>
                  <tr>
                    <td>Localization</td>
                    <td className="num">Whole-image only</td>
                  </tr>
                </tbody>
              </table>
              <p className="caption">
                {modelInfo?.disclaimer ??
                  'Visual screening estimate only, not a laboratory diagnosis. Unknown species and non-leaf objects are rejected or marked uncertain.'}
              </p>
            </div>
          </div>
        </section>

        <section id="evaluation" className="section-block">
          <div className="section-index mono">03 / Evaluation</div>
          <h2 className="section-heading">Measured holdout performance</h2>

          {!evaluation?.available ? (
            <div className="panel">
              <p style={{ margin: 0, color: 'var(--text-secondary)' }}>
                Evaluation report has not been generated yet. Run{' '}
                <span className="mono">python -m ml.evaluate</span> after training and calibration.
              </p>
            </div>
          ) : (
            <>
              <div className="stats-row">
                <div className="stat-card">
                  <div className="kv-label">Leaf acceptance recall (ctrl)</div>
                  <div className="stat-figure">{formatPct(ctrlLeaf?.leaf_acceptance_recall)}</div>
                  <div className="kv-label mono">n = {ctrlLeaf?.actual_leaves ?? 0} leaves</div>
                </div>
                <div className="stat-card">
                  <div className="kv-label">Strict negative rejection</div>
                  <div className="stat-figure">{formatPct(ctrlLeaf?.strict_negative_rejection)}</div>
                  <div className="kv-label mono">n = {ctrlLeaf?.actual_non_leaves ?? 0} negatives</div>
                </div>
                <div className="stat-card">
                  <div className="kv-label">Controlled disease macro-F1</div>
                  <div className="stat-figure">{formatPct(ctrlDis?.macro_f1)}</div>
                  <div className="kv-label mono">coverage {formatPct(ctrlDis?.coverage)}</div>
                </div>
                <div className="stat-card">
                  <div className="kv-label">CPU latency (p50 / p95)</div>
                  <div className="stat-figure">
                    {evaluation.latency_cpu ? `${evaluation.latency_cpu.p50_ms} ms` : '—'}
                  </div>
                  <div className="kv-label mono">
                    p95 {evaluation.latency_cpu ? `${evaluation.latency_cpu.p95_ms} ms` : '—'}
                  </div>
                </div>
              </div>

              <div className="scope-grid">
                <div className="panel" style={{ maxHeight: 380, overflowY: 'auto' }}>
                  <h3 className="panel-title" style={{ marginBottom: 12 }}>
                    Per-class disease F1 (controlled holdout)
                  </h3>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Class</th>
                        <th className="num">Precision</th>
                        <th className="num">Recall</th>
                        <th className="num">F1</th>
                        <th className="num">Support</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ctrlDis?.per_class &&
                        Object.entries(ctrlDis.per_class).map(([name, m]) => (
                          <tr key={name}>
                            <td className="mono" style={{ fontSize: 12 }}>
                              {name}
                            </td>
                            <td className="num">{formatPct(m.precision)}</td>
                            <td className="num">{formatPct(m.recall)}</td>
                            <td className="num">{formatPct(m.f1)}</td>
                            <td className="num">{m.support}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>

                <div className="panel">
                  <h3 className="panel-title" style={{ marginBottom: 12 }}>
                    Domain &amp; OOD summary
                  </h3>
                  <table className="data-table">
                    <tbody>
                      <tr>
                        <td>Hard negative strict rejection</td>
                        <td className="num">{formatPct(ctrlLeaf?.hard_negative_strict_rejection)}</td>
                      </tr>
                      <tr>
                        <td>PlantDoc field leaf recall</td>
                        <td className="num">
                          {formatPct(evaluation.field_test_plantdoc?.leaf_screening?.leaf_acceptance_recall)}
                        </td>
                      </tr>
                      <tr>
                        <td>PlantDoc field disease macro-F1</td>
                        <td className="num">{formatPct(fieldDis?.macro_f1)}</td>
                      </tr>
                      <tr>
                        <td>PlantDoc field end-to-end accuracy</td>
                        <td className="num">{formatPct(fieldDis?.end_to_end_accuracy)}</td>
                      </tr>
                      <tr>
                        <td>OOD unseen crop false diagnosis rate</td>
                        <td className="num">
                          {formatPct(evaluation.ood_test?.unknown_species_false_diagnosis_rate)}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </section>

        <footer className="footer">
          <span>LeafGuard AI · MobileNetV3-Small dual-head screening</span>
          <span className="mono">Visual screening only · Not a laboratory diagnosis</span>
        </footer>
      </main>
    </div>
  )
}
