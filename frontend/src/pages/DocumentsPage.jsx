import { useEffect, useMemo, useRef, useState } from 'react'
import { fetchDocuments, uploadDocument } from '../api.js'

const TYPE_OPTIONS = [
  { value: 'annual_report', label: 'Rapport Annuel' },
  { value: 'interim_report', label: 'Rapport Semestriel' },
  { value: 'esg_report', label: 'Rapport ESG' },
  { value: 'quarterly_release', label: 'Communiqué Trimestriel' },
  { value: 'earnings_presentation', label: 'Présentation Résultats' },
  { value: 'proxy_form', label: 'Formulaire de vote' },
]

function formatDate(iso) {
  if (!iso) return null
  return new Date(iso).toLocaleDateString('fr-FR', { day: '2-digit', month: 'short', year: 'numeric' })
}

// --------------------------------------------------------------------- //
// Upload — real: saves the file + registers a pending Document row.
// Ingestion (Docling parsing) stays a manual follow-up, and the UI says so.
// --------------------------------------------------------------------- //
function UploadZone({ onUploaded }) {
  const [pendingFile, setPendingFile] = useState(null)
  const [year, setYear] = useState(new Date().getFullYear())
  const [type, setType] = useState('annual_report')
  const [language, setLanguage] = useState('fr')
  const [dragOver, setDragOver] = useState(false)
  const [status, setStatus] = useState('idle') // idle | uploading | error
  const [error, setError] = useState(null)
  const inputRef = useRef(null)

  function pickFile(file) {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setError('Seuls les fichiers PDF sont acceptés.')
      return
    }
    setError(null)
    setPendingFile(file)
  }

  async function confirmUpload() {
    setStatus('uploading')
    setError(null)
    try {
      const doc = await uploadDocument(pendingFile, { year, documentType: type, language })
      onUploaded(doc)
      setPendingFile(null)
      setStatus('idle')
    } catch (e) {
      setError(e.message)
      setStatus('error')
    }
  }

  if (pendingFile) {
    return (
      <div className="upload-confirm">
        <div className="upload-confirm-file">
          <span aria-hidden="true">📄</span> {pendingFile.name}
          <span className="upload-confirm-size">({(pendingFile.size / 1024 / 1024).toFixed(1)} Mo)</span>
        </div>
        <div className="upload-confirm-fields">
          <label>
            Année
            <input type="number" value={year} onChange={(e) => setYear(e.target.value)} min="2000" max="2100" />
          </label>
          <label>
            Type
            <select value={type} onChange={(e) => setType(e.target.value)}>
              {TYPE_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          </label>
          <label>
            Langue
            <select value={language} onChange={(e) => setLanguage(e.target.value)}>
              <option value="fr">Français</option>
              <option value="en">English</option>
            </select>
          </label>
        </div>
        {error && <p className="err">{error}</p>}
        <div className="upload-confirm-actions">
          <button className="btn-ghost" onClick={() => { setPendingFile(null); setError(null) }}>Annuler</button>
          <button className="submit-btn" onClick={confirmUpload} disabled={status === 'uploading'}>
            {status === 'uploading' ? 'Envoi…' : 'Ajouter le document'}
          </button>
        </div>
      </div>
    )
  }

  return (
    <div
      className={`upload-zone upload-zone--big ${dragOver ? 'drag-over' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => { e.preventDefault(); setDragOver(false); pickFile(e.dataTransfer.files?.[0]) }}
      onClick={() => inputRef.current?.click()}
      role="button" tabIndex={0}
    >
      <input
        ref={inputRef} type="file" accept="application/pdf" hidden
        onChange={(e) => pickFile(e.target.files?.[0])}
      />
      <span className="upload-icon" aria-hidden="true">⬆</span>
      <div className="upload-title">Glissez-déposez un PDF, ou cliquez pour parcourir</div>
      <div className="upload-sub">PDF uniquement, max 50 Mo — l'indexation se fait ensuite via <code>manage.py ingest_v2</code></div>
      {error && <p className="err">{error}</p>}
    </div>
  )
}

// --------------------------------------------------------------------- //
// Document card
// --------------------------------------------------------------------- //
function DocCard({ doc }) {
  return (
    <div className="doc-card">
      <div className="doc-card-icon" aria-hidden="true">📄</div>
      <div className="doc-card-body">
        <div className="doc-card-title">{doc.title}</div>
        <div className="doc-card-meta">
          {doc.type_label} · {doc.language.toUpperCase()}
          {doc.page_count ? ` · ${doc.page_count} pages` : ''}
          {doc.uploaded_at ? ` · ajouté le ${formatDate(doc.uploaded_at)}` : ''}
        </div>
      </div>
      <div className="doc-card-status">
        <span className={`doc-status ${doc.vectorized ? 'ok' : 'pending'}`}>
          {doc.vectorized ? 'Vectorisé' : 'En attente'}
        </span>
        {doc.vectorized && <span className="doc-chunks">{doc.chunks} chunks</span>}
      </div>
    </div>
  )
}

function YearGroup({ year, docs, defaultOpen }) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <section className="year-group">
      <button className="year-group-head" onClick={() => setOpen((o) => !o)}>
        <span className={`year-chevron ${open ? 'open' : ''}`} aria-hidden="true">›</span>
        <span className="year-label">{year}</span>
        <span className="year-count">{docs.length} document{docs.length > 1 ? 's' : ''}</span>
      </button>
      {open && (
        <div className="year-group-body">
          {docs.map((d) => <DocCard doc={d} key={d.id} />)}
        </div>
      )}
    </section>
  )
}

export default function DocumentsPage() {
  const [docs, setDocs] = useState(null)
  const [error, setError] = useState(null)
  const [query, setQuery] = useState('')
  const [typeFilter, setTypeFilter] = useState('all')
  const [groupBy, setGroupBy] = useState('year') // 'year' | 'type'

  useEffect(() => {
    fetchDocuments().then((d) => setDocs(d.documents)).catch((e) => setError(e.message))
  }, [])

  function handleUploaded(doc) {
    setDocs((prev) => [doc, ...(prev || [])])
  }

  const filtered = useMemo(() => {
    if (!docs) return []
    const q = query.trim().toLowerCase()
    return docs.filter((d) => {
      if (typeFilter !== 'all' && d.type_label !== typeFilter) return false
      if (!q) return true
      return d.title.toLowerCase().includes(q) || String(d.year).includes(q)
    })
  }, [docs, query, typeFilter])

  const groups = useMemo(() => {
    const key = groupBy === 'year' ? (d) => d.year : (d) => d.type_label
    const map = new Map()
    for (const d of filtered) {
      const k = key(d)
      if (!map.has(k)) map.set(k, [])
      map.get(k).push(d)
    }
    return [...map.entries()].sort((a, b) => (groupBy === 'year' ? b[0] - a[0] : String(a[0]).localeCompare(String(b[0]))))
  }, [filtered, groupBy])

  const totalChunks = docs?.reduce((sum, d) => sum + d.chunks, 0) ?? 0

  return (
    <div className="documents-page">
      <header className="documents-header">
        <div>
          <h1>Répertoire de documents</h1>
          <p>La base de connaissances financière de HPS — {docs ? `${docs.length} documents, ${totalChunks.toLocaleString('fr-FR')} passages vectorisés.` : 'chargement…'}</p>
        </div>
      </header>

      <UploadZone onUploaded={handleUploaded} />

      <div className="documents-toolbar">
        <div className="docs-search docs-search--wide">
          <span className="docs-search-icon" aria-hidden="true">🔍</span>
          <input
            type="text" placeholder="Rechercher un document ou une année…"
            value={query} onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <select value={typeFilter} onChange={(e) => setTypeFilter(e.target.value)} className="doc-filter-select">
          <option value="all">Tous les types</option>
          {TYPE_OPTIONS.map((o) => <option key={o.value} value={o.label}>{o.label}</option>)}
        </select>
        <div className="sort-toggle">
          <button className={groupBy === 'year' ? 'active' : ''} onClick={() => setGroupBy('year')}>Trier par année</button>
          <button className={groupBy === 'type' ? 'active' : ''} onClick={() => setGroupBy('type')}>Trier par type</button>
        </div>
      </div>

      <div className="documents-groups">
        {error && <p className="err">Impossible de charger les documents : {error}</p>}
        {!docs && !error && <p className="docs-loading">Chargement…</p>}
        {docs && groups.length === 0 && <p className="docs-empty">Aucun document ne correspond à ces critères.</p>}
        {groups.map(([key, groupDocs], i) => (
          <YearGroup year={key} docs={groupDocs} key={key} defaultOpen={i < 3} />
        ))}
      </div>
    </div>
  )
}
