import { Download, Trash2 } from 'lucide-react'
import type { InspectionHistoryItem } from '../types'

interface Props {
  items: InspectionHistoryItem[]
  onClear: () => void
}

export function HistoryPanel({ items, onClear }: Props) {
  function exportHistory() {
    const blob = new Blob([JSON.stringify(items, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `leafguard-inspections-${Date.now()}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <section className="section-block">
      <div className="panel-header">
        <div>
          <div className="section-index mono">Session log</div>
          <h2 className="section-heading" style={{ margin: 0 }}>
            Inspection history ({items.length})
          </h2>
        </div>
        {items.length > 0 && (
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="btn btn-secondary" onClick={exportHistory}>
              <Download size={14} strokeWidth={1.5} />
              <span>Export JSON</span>
            </button>
            <button type="button" className="btn btn-secondary" onClick={onClear}>
              <Trash2 size={14} strokeWidth={1.5} />
              <span>Clear</span>
            </button>
          </div>
        )}
      </div>

      <div className="panel">
        {items.length === 0 ? (
          <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: 14 }}>
            No inspections recorded in this session yet.
          </p>
        ) : (
          <table className="data-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>File</th>
                <th>Leaf status</th>
                <th>Diagnosis</th>
                <th className="num">Latency</th>
              </tr>
            </thead>
            <tbody>
              {items.map((it) => (
                <tr key={it.id}>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {it.timestamp}
                  </td>
                  <td>{it.filename}</td>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {it.result.status}
                  </td>
                  <td>
                    {it.result.diagnosis_status === 'SUPPORTED'
                      ? `${it.result.crop} — ${it.result.disease}`
                      : it.result.diagnosis_status}
                  </td>
                  <td className="num">{it.result.inference_ms.toFixed(1)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  )
}
