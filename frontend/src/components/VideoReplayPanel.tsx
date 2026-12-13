import { useRef, useState, type ChangeEvent } from 'react'
import { Download, Film, Loader2, Upload } from 'lucide-react'
import type { VideoAnalysisReport } from '../types'

export function VideoReplayPanel() {
  const [videoFile, setVideoFile] = useState<File | null>(null)
  const [sampleFps, setSampleFps] = useState(3)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [report, setReport] = useState<VideoAnalysisReport | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const abortRef = useRef<AbortController | null>(null)

  function onFileChange(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]
    if (f) {
      setVideoFile(f)
      setReport(null)
      setError(null)
    }
  }

  async function runReplay() {
    if (!videoFile) return
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    const timer = window.setTimeout(() => ctrl.abort(), 120_000)

    setLoading(true)
    setError(null)
    try {
      const form = new FormData()
      form.append('video', videoFile)
      const res = await fetch(`/api/v1/analyze-video?sample_fps=${sampleFps}&max_frames=120`, {
        method: 'POST',
        body: form,
        signal: ctrl.signal,
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ reason: `HTTP ${res.status}` }))
        throw new Error(err.reason || err.detail || `HTTP ${res.status}`)
      }
      setReport((await res.json()) as VideoAnalysisReport)
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setError((err as Error).message || 'Video analysis failed.')
      }
    } finally {
      window.clearTimeout(timer)
      setLoading(false)
    }
  }

  function downloadReport() {
    if (!report) return
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `leafguard-video-${Date.now()}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="bench-grid">
      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Recorded drone / field video replay</h2>
          <span className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            MP4, MOV, AVI · max 50 MB
          </span>
        </div>

        <input
          ref={inputRef}
          type="file"
          accept="video/mp4,video/quicktime,video/x-msvideo,video/webm"
          onChange={onFileChange}
          hidden
        />

        <div
          className="dropzone"
          role="button"
          tabIndex={0}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click()
          }}
        >
          <Film size={28} strokeWidth={1.5} style={{ color: 'var(--text-muted)', marginBottom: 12 }} />
          <div style={{ fontWeight: 500, marginBottom: 4 }}>
            {videoFile ? videoFile.name : 'Select recorded MP4 footage for deterministic replay'}
          </div>
          <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
            Live drone stream adapter is pending P2 hardware confirmation; recorded replay is active.
          </div>
        </div>

        <div className="controls-row">
          <label className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
            Sample FPS:
            <select
              value={sampleFps}
              onChange={(e) => setSampleFps(Number(e.target.value))}
              style={{ marginLeft: 8, padding: '4px 8px', borderRadius: 6 }}
            >
              <option value={1}>1 fps</option>
              <option value={3}>3 fps</option>
              <option value={5}>5 fps</option>
            </select>
          </label>

          <button type="button" className="btn btn-primary" disabled={!videoFile || loading} onClick={runReplay}>
            {loading ? <Loader2 size={16} strokeWidth={1.5} /> : <Upload size={16} strokeWidth={1.5} />}
            <span>{loading ? 'Processing frames' : 'Analyze video'}</span>
          </button>
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Replay summary</h2>
          {report && (
            <button type="button" className="btn btn-secondary" onClick={downloadReport}>
              <Download size={14} strokeWidth={1.5} />
              <span>Export JSON</span>
            </button>
          )}
        </div>

        {error && <div className="verdict-box negative">{error}</div>}
        {!report && !error && (
          <div className="verdict-box">
            <p className="verdict-reason" style={{ margin: 0 }}>
              Upload recorded field or drone MP4 footage to inspect sampled frame verdicts, throughput (FPS),
              and condition aggregation. Whole-frame classification only (no bounding boxes).
            </p>
          </div>
        )}

        {report && (
          <>
            <div className="meta-table" style={{ paddingTop: 0, borderTop: 'none', marginBottom: 16 }}>
              <div>
                <div className="kv-label">Sampled / Read</div>
                <div className="mono" style={{ fontSize: 14 }}>
                  {report.sampled_frames_processed} / {report.total_frames_read}
                </div>
              </div>
              <div>
                <div className="kv-label">Latency p95</div>
                <div className="mono" style={{ fontSize: 14 }}>
                  {report.p95_ms} ms
                </div>
              </div>
              <div>
                <div className="kv-label">Throughput</div>
                <div className="mono" style={{ fontSize: 14 }}>
                  {report.sustained_fps} fps
                </div>
              </div>
            </div>

            <div className="kv-label">Condition counts (supported frames)</div>
            <table className="data-table" style={{ marginTop: 6 }}>
              <tbody>
                {Object.keys(report.condition_counts).length === 0 ? (
                  <tr>
                    <td colSpan={2} style={{ color: 'var(--text-muted)' }}>
                      No supported disease detections above thresholds.
                    </td>
                  </tr>
                ) : (
                  Object.entries(report.condition_counts).map(([lbl, cnt]) => (
                    <tr key={lbl}>
                      <td className="mono" style={{ fontSize: 12 }}>
                        {lbl}
                      </td>
                      <td className="num">{cnt}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </>
        )}
      </div>
    </div>
  )
}
