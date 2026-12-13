import { ExternalLink, ShieldCheck } from 'lucide-react'
import type { AdvisoryEntry } from '../types'

interface Props {
  advisory: AdvisoryEntry
}

export function AdvisoryPanel({ advisory }: Props) {
  return (
    <div className="disease-card" style={{ marginTop: 12 }}>
      <div className="verdict-row" style={{ marginBottom: 8 }}>
        <div className="verdict-title" style={{ fontSize: 14 }}>
          <ShieldCheck size={16} strokeWidth={1.5} />
          <span>{advisory.disease_name}</span>
        </div>
        <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
          {advisory.review_status}
        </span>
      </div>

      <div className="kv-label">Symptoms</div>
      <ul style={{ margin: '4px 0 12px', paddingLeft: 18, fontSize: 13, color: 'var(--text-secondary)' }}>
        {advisory.symptoms.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ul>

      <div className="kv-label">Prevention &amp; IPM guidance</div>
      <ul style={{ margin: '4px 0 12px', paddingLeft: 18, fontSize: 13, color: 'var(--text-secondary)' }}>
        {[...advisory.prevention, ...advisory.ipm_management].map((p) => (
          <li key={p}>{p}</li>
        ))}
      </ul>

      <div className="kv-label">Next steps</div>
      <ul style={{ margin: '4px 0 12px', paddingLeft: 18, fontSize: 13, color: 'var(--text-secondary)' }}>
        {advisory.next_steps.map((n) => (
          <li key={n}>{n}</li>
        ))}
      </ul>

      {advisory.sources.length > 0 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 8 }}>
          {advisory.sources.map((src) => (
            <a
              key={src.url}
              href={src.url}
              target="_blank"
              rel="noreferrer"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                fontSize: 12,
                color: 'var(--accent)',
                textDecoration: 'none',
              }}
            >
              <ExternalLink size={12} strokeWidth={1.5} />
              <span>{src.title}</span>
            </a>
          ))}
        </div>
      )}

      <p className="caption" style={{ marginTop: 8 }}>
        {advisory.disclaimer} · Reviewed {advisory.review_date}
      </p>
    </div>
  )
}
