import { useEffect, useMemo, useState } from 'react'
import { createPortal } from 'react-dom'
import { fetchPreview, documentFileUrl } from '../api.js'

const ZOOM_MIN = 0.6
const ZOOM_MAX = 2.5
const ZOOM_STEP = 0.2

// Same (document_id, page) can be cited by more than one tool call — collapse
// those into one entry rather than repeating the source.
function dedupeSources(sources) {
  const priority = { verified: 3, partial: 2, candidate: 1, rejected: 0 }
  const selected = new Map()
  for (const source of sources || []) {
    const key = sourceKey(source)
    const status = evidenceStatus(source)
    const current = selected.get(key)
    if (!current || (priority[status] || 0) > (priority[evidenceStatus(current)] || 0)) {
      selected.set(key, source)
    }
  }
  return [...selected.values()]
}

function sourceKey(source) {
  if (!source) return null
  return `${source.document_id ?? source.source ?? 'source'}-${source.page ?? 'sans-page'}`
}

function evidenceStatus(source) {
  return source?.evidence_status || (source?.verified ? 'verified' : 'partial')
}

function RelevanceBadge({ source }) {
  const status = evidenceStatus(source)
  const labels = {
    verified: '✓ Donnée vérifiée',
    partial: 'Preuve partielle',
    candidate: 'Source candidate',
    rejected: 'Source rejetée',
  }
  return (
    <div className="evidence-badges">
      {source.rank && (
        <span className="ev-badge ev-badge-rank">
          {source.rank === 1 ? 'Résultat le plus pertinent' : `${source.rank}ᵉ résultat le plus pertinent`}
        </span>
      )}
      <span className={`ev-badge ev-badge-${status}`}>
        {labels[status] || labels.candidate}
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
  const [tab, setTab] = useState('highlight')
  const [previewOpen, setPreviewOpen] = useState(false)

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
    if (!active.document_id) {
      setPreview(null)
      setError(null)
      setStatus('unavailable')
      return
    }
    let cancelled = false
    setStatus('loading')
    fetchPreview(active.document_id, page, active.quote || '')
      .then((data) => { if (!cancelled) { setPreview(data); setStatus('ready') } })
      .catch((e) => { if (!cancelled) { setError(e.message); setStatus('error') } })
    return () => { cancelled = true }
  }, [active, page])

  useEffect(() => {
    function onKey(e) { if (e.key === 'Escape' && !previewOpen) onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose, previewOpen])

  useEffect(() => {
    if (!previewOpen) return undefined
    function onKey(e) { if (e.key === 'Escape') setPreviewOpen(false) }
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    window.addEventListener('keydown', onKey)
    return () => {
      document.body.style.overflow = previousOverflow
      window.removeEventListener('keydown', onKey)
    }
  }, [previewOpen])

  if (items.length === 0 || !active) return null

  const canPrev = page > 1
  const canNext = !preview?.totalPages || page < preview.totalPages

  return (
    <aside className="evidence-panel" aria-label="Preuve documentaire">
      <div className="evidence-head">
        <div>
          <div className="evidence-title">Preuve sélectionnée</div>
          <div className="evidence-sub">Détail traçable de l’affirmation</div>
        </div>
        <button className="modal-close" onClick={onClose} aria-label="Fermer le panneau">✕</button>
      </div>

      <div className="evidence-tabs" role="tablist" aria-label="Détails de la preuve">
        {[
          ['highlight', 'Surlignage'],
          ['sources', 'Source'],
          ['metadata', 'Métadonnées'],
          ['technical', 'Technique'],
        ].map(([id, label]) => (
          <button
            key={id}
            role="tab"
            aria-selected={tab === id}
            className={tab === id ? 'active' : ''}
            onClick={() => setTab(id)}
          >{label}</button>
        ))}
      </div>

      <div className="evidence-proof-nav">
        <span>Preuve #{activeIndex + 1}</span>
        <div>
          <button
            onClick={() => setActiveIndex((index) => Math.max(0, index - 1))}
            disabled={activeIndex === 0}
            aria-label="Preuve précédente"
          >‹</button>
          <strong>{activeIndex + 1} / {items.length}</strong>
          <button
            onClick={() => setActiveIndex((index) => Math.min(items.length - 1, index + 1))}
            disabled={activeIndex === items.length - 1}
            aria-label="Preuve suivante"
          >›</button>
        </div>
      </div>

      {tab === 'sources' && <div className="evidence-list">
        {items.map((s, i) => (
          <button
            key={i}
            className={`evidence-item ${i === activeIndex ? 'active' : ''}`}
            onClick={() => setActiveIndex(i)}
          >
            <span className="evidence-pdf-icon" aria-hidden="true">PDF</span>
            <span className="evidence-item-body">
              <strong className="evidence-item-title">
                {s.source || `Document ${s.document_id}`}{s.page ? `, page ${s.page}` : ''}
              </strong>
              <span className="evidence-item-meta">
                {s.year ? `${s.year} · ` : ''}
                {evidenceStatus(s) === 'verified' ? 'vérifiée' : evidenceStatus(s) === 'partial' ? 'preuve partielle' : 'source candidate'}
                {s.section ? ` · ${s.section}` : ''}
              </span>
            </span>
          </button>
        ))}
      </div>}

      <div className="evidence-viewer">
        {(tab === 'highlight' || tab === 'sources') && active.quote && (
          <section className="evidence-detail-section">
            <h3>Passage exact</h3>
            <mark className="evidence-exact-quote">{active.quote}</mark>
          </section>
        )}

        {(tab === 'metadata' || tab === 'technical') && (
          <section className="evidence-detail-section">
            <h3>{tab === 'metadata' ? 'Métadonnées' : 'Détails techniques'}</h3>
            <dl className="evidence-detail-grid">
              <div><dt>Indicateur associé</dt><dd>{active.metric_label || active.metric_name || active.candidate_for?.join(', ') || 'Non communiqué'}</dd></div>
              <div><dt>Exercice concerné</dt><dd>{active.candidate_year || active.year || 'Non communiqué'}</dd></div>
              <div><dt>Type de preuve</dt><dd>{active.section || 'Passage documentaire'}</dd></div>
              <div><dt>Méthode d’extraction</dt><dd>{active.extraction_method || 'Non communiqué'}</dd></div>
              <div><dt>Date d’extraction</dt><dd>{active.extracted_at || active.extraction_date || 'Non communiquée'}</dd></div>
              <div><dt>Rang de recherche</dt><dd>{active.rank || 'Non communiqué'}</dd></div>
              <div><dt>Confiance</dt><dd>{active.confidence != null ? `${Math.round(active.confidence * 100)} %` : (active.verified ? 'Vérifiée' : 'Non communiquée')}</dd></div>
              <div><dt>Tags</dt><dd>{active.tags?.join?.(', ') || active.candidate_for?.join?.(', ') || active.section || 'Aucun tag communiqué'}</dd></div>
            </dl>
          </section>
        )}

        {(tab === 'highlight' || tab === 'sources') && (
          <section className="evidence-source-detail">
            <h3>Source</h3>
            <strong>{active.source || `Document ${active.document_id}`}</strong>
            <span>Page {active.page}{active.section ? ` · ${active.section}` : ''}</span>
          </section>
        )}

        <h3 className="evidence-preview-title">Aperçu du document</h3>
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
          {active.document_id && (
            <a
              className="ev-tool-link"
              href={documentFileUrl(active.document_id, page)}
              target="_blank" rel="noreferrer"
            >
              Ouvrir le PDF complet ↗
            </a>
          )}
        </div>

        <div className="evidence-page-frame">
          {status === 'loading' && <div className="modal-loading"><span className="spin" /> Chargement…</div>}
          {status === 'unavailable' && <div className="modal-loading">Référence conservée, mais aperçu PDF indisponible.</div>}
          {status === 'error' && <div className="err">Impossible de charger cette page : {error}</div>}
          {status === 'ready' && preview && (
            <div className="evidence-page-scroll">
              <button className="evidence-page-button" onClick={() => setPreviewOpen(true)} aria-label="Agrandir l’aperçu de la page">
                <img
                  src={preview.url}
                  alt={`Page ${page} du document ${active.source || active.document_id}`}
                  style={{ transform: `scale(${zoom})` }}
                  className="evidence-page-img"
                />
                <span className="evidence-expand-hint">Agrandir</span>
              </button>
            </div>
          )}
        </div>

        <RelevanceBadge source={active} />
      </div>
      {previewOpen && preview && createPortal(
        <div className="document-lightbox" role="dialog" aria-modal="true" aria-label="Aperçu agrandi du document" onClick={() => setPreviewOpen(false)}>
          <div className="document-lightbox-dialog" onClick={(e) => e.stopPropagation()}>
            <header>
              <div>
                <strong>{active.source || `Document ${active.document_id}`}</strong>
                <span>Page {page}{preview.totalPages ? ` sur ${preview.totalPages}` : ''}</span>
              </div>
              <button className="modal-close" onClick={() => setPreviewOpen(false)} aria-label="Fermer l’aperçu">✕</button>
            </header>
            <div className="document-lightbox-toolbar">
              <button className="ev-tool-btn" disabled={!canPrev} onClick={() => setPage((p) => Math.max(1, p - 1))}>‹</button>
              <span>Page {page}{preview.totalPages ? ` / ${preview.totalPages}` : ''}</span>
              <button className="ev-tool-btn" disabled={!canNext} onClick={() => setPage((p) => p + 1)}>›</button>
              <button className="ev-tool-btn" onClick={() => setZoom((z) => Math.max(ZOOM_MIN, z - ZOOM_STEP))}>−</button>
              <span>{Math.round(zoom * 100)}%</span>
              <button className="ev-tool-btn" onClick={() => setZoom((z) => Math.min(ZOOM_MAX, z + ZOOM_STEP))}>+</button>
              <a href={documentFileUrl(active.document_id, page)} target="_blank" rel="noreferrer">Ouvrir le PDF complet ↗</a>
            </div>
            <div className="document-lightbox-canvas">
              <div className="document-lightbox-page" style={{ width: `${Math.round(zoom * 100)}%` }}>
                <img src={preview.url} alt={`Page ${page} agrandie`} />
              </div>
            </div>
            {active.quote && <mark className="document-lightbox-quote">{active.quote}</mark>}
          </div>
        </div>,
        document.body,
      )}
    </aside>
  )
}
