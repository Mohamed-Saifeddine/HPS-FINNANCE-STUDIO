import { useEffect, useMemo, useState } from 'react'
import { fetchPreview, documentFileUrl } from '../api.js'

const ZOOM_MIN = 0.6
const ZOOM_MAX = 2.5
const ZOOM_STEP = 0.2

// Same (document_id, page) can be cited by more than one tool call — collapse
// those into one entry rather than repeating the source.
function dedupeSources(sources) {
  const seen = new Set()
  return (sources || []).filter((s) => {
    const key = `${s.document_id}-${s.page}`
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

function sourceKey(source) {
  if (!source) return null
  return `${source.document_id}-${source.page}`
}

function RelevanceBadge({ rank, verified }) {
  return (
    <div className="evidence-badges">
      {rank && (
        <span className="ev-badge ev-badge-rank">
          {rank === 1 ? 'Résultat le plus pertinent' : `${rank}ᵉ résultat le plus pertinent`}
        </span>
      )}
      <span className={`ev-badge ${verified ? 'ev-badge-verified' : 'ev-badge-plain'}`}>
        {verified ? '✓ Donnée vérifiée' : 'Passage retrouvé'}
      </span>
    </div>
  )
}

// The "Evidence Panel": a live PDF viewer bound to one cited source at a
// time, with zoom + page navigation + a link to the full document, plus the
// exact passage the agent used, highlighted like a marker.
export default function EvidencePanel({ sources, activeSourceKey, onClose }) {
  const items = useMemo(() => dedupeSources(sources), [sources])
  const [activeIndex, setActiveIndex] = useState(0)
  const [page, setPage] = useState(items[0]?.page)
  const [zoom, setZoom] = useState(1)
  const [preview, setPreview] = useState(null) // { url, totalPages }
  const [status, setStatus] = useState('loading') // loading | ready | error
  const [error, setError] = useState(null)

  const active = items[activeIndex]

  useEffect(() => {
    if (!activeSourceKey) return
    const nextIndex = items.findIndex((item) => sourceKey(item) === activeSourceKey)
    if (nextIndex >= 0) setActiveIndex(nextIndex)
  }, [activeSourceKey, items])

  // Reset to the cited page + default zoom whenever the selected source changes.
  useEffect(() => {
    setPage(items[activeIndex]?.page)
    setZoom(1)
  }, [activeIndex, items])

  useEffect(() => {
    if (!active || !page) return
    let cancelled = false
    setStatus('loading')
    fetchPreview(active.document_id, page)
      .then((data) => { if (!cancelled) { setPreview(data); setStatus('ready') } })
      .catch((e) => { if (!cancelled) { setError(e.message); setStatus('error') } })
    return () => { cancelled = true }
  }, [active, page])

  useEffect(() => {
    function onKey(e) { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  if (items.length === 0 || !active) return null

  const canPrev = page > 1
  const canNext = !preview?.totalPages || page < preview.totalPages

  return (
    <aside className="evidence-panel">
      <div className="evidence-head">
        <div>
          <div className="evidence-title">Sources ({items.length})</div>
          <div className="evidence-sub">Preuves utilisées pour construire la réponse</div>
        </div>
        <button className="modal-close" onClick={onClose} aria-label="Fermer le panneau">✕</button>
      </div>

      <div className="evidence-list">
        {items.map((s, i) => (
          <button
            key={i}
            className={`evidence-item ${i === activeIndex ? 'active' : ''}`}
            onClick={() => setActiveIndex(i)}
          >
            <span className="evidence-item-icon" aria-hidden="true">📄</span>
            <span className="evidence-item-body">
              <span className="evidence-item-title">{s.source || `Document ${s.document_id}`}</span>
              <span className="evidence-item-meta">
                {s.year ? `${s.year} · ` : ''}p.{s.page}{s.section ? ` · ${s.section}` : ''}
              </span>
            </span>
          </button>
        ))}
      </div>

      <div className="evidence-viewer">
        <div className="evidence-toolbar">
          <div className="evidence-toolbar-group">
            <button
              className="ev-tool-btn"
              disabled={!canPrev}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              aria-label="Page précédente"
            >‹</button>
            <span className="evidence-page-indicator">
              Page {page}{preview?.totalPages ? ` / ${preview.totalPages}` : ''}
            </span>
            <button
              className="ev-tool-btn"
              disabled={!canNext}
              onClick={() => setPage((p) => p + 1)}
              aria-label="Page suivante"
            >›</button>
          </div>
          <div className="evidence-toolbar-group">
            <button className="ev-tool-btn" onClick={() => setZoom((z) => Math.max(ZOOM_MIN, z - ZOOM_STEP))} aria-label="Zoom arrière">–</button>
            <span className="evidence-zoom-indicator">{Math.round(zoom * 100)}%</span>
            <button className="ev-tool-btn" onClick={() => setZoom((z) => Math.min(ZOOM_MAX, z + ZOOM_STEP))} aria-label="Zoom avant">+</button>
          </div>
          <a
            className="ev-tool-link"
            href={documentFileUrl(active.document_id, page)}
            target="_blank" rel="noreferrer"
          >
            Ouvrir le PDF complet ↗
          </a>
        </div>

        <div className="evidence-page-frame">
          {status === 'loading' && <div className="modal-loading"><span className="spin" /> Chargement…</div>}
          {status === 'error' && <div className="err">Impossible de charger cette page : {error}</div>}
          {status === 'ready' && preview && (
            <div className="evidence-page-scroll">
              <img
                src={preview.url}
                alt={`Page ${page} du document ${active.source || active.document_id}`}
                style={{ transform: `scale(${zoom})` }}
                className="evidence-page-img"
              />
            </div>
          )}
        </div>

        {active.quote && (
          <div className="modal-quote-wrap">
            <div className="modal-quote-label">Passage exact utilisé par l'agent</div>
            <mark className="modal-quote">{active.quote}</mark>
          </div>
        )}

        <RelevanceBadge rank={active.rank} verified={active.verified} />
      </div>
    </aside>
  )
}
