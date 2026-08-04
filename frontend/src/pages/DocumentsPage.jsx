import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react'
import { documentFileUrl, fetchDocuments, uploadDocument } from '../api.js'
import './DocumentsPage.css'

const AGENTS = [
  { id: 'multi', label: 'Multi-agent (superviseur)' },
  { id: 'financial', label: 'Agent financier' },
  { id: 'single', label: 'Agent unique (baseline)' },
]

const TYPE_OPTIONS = [
  { value: 'annual_report', label: 'Rapport Annuel' },
  { value: 'interim_report', label: 'Rapport Semestriel' },
  { value: 'esg_report', label: 'Rapport ESG' },
  { value: 'quarterly_release', label: 'Communiqué Trimestriel' },
  { value: 'earnings_presentation', label: 'Présentation Résultats' },
  { value: 'proxy_form', label: 'Formulaire de vote' },
]

const TYPE_COLORS = ['#ff2d36', '#ff7808', '#ffc30f', '#f6c77c', '#9aa1ab']

function formatDate(iso) {
  if (!iso) return 'Non ingéré'
  return new Date(iso).toLocaleDateString('fr-FR', { day: '2-digit', month: 'short', year: 'numeric' })
}

function Icon({ name }) {
  const paths = {
    upload: ['M12 3v12', 'm7 8 5-5 5 5', 'M5 19h14'],
    file: ['M7 3h7l4 4v14H7z', 'M14 3v5h5', 'M9 13h6', 'M9 17h4'],
    layers: ['m12 3 8 4-8 4-8-4 8-4Z', 'm4 12 8 4 8-4', 'm4 17 8 4 8-4'],
    calendar: ['M8 2v4', 'M16 2v4', 'M3 10h18', 'M5 5h14v16H5z'],
    shield: ['M12 3 20 7v5c0 5-3.5 8-8 9-4.5-1-8-4-8-9V7l8-4Z', 'm9 12 2 2 4-5'],
    search: ['M10.5 18a7.5 7.5 0 1 1 0-15 7.5 7.5 0 0 1 0 15Z', 'M16 16l5 5'],
    chevron: ['m9 18 6-6-6-6'],
    external: ['M14 3h7v7', 'M10 14 21 3', 'M21 14v7H3V3h7'],
    book: ['M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21V5.5Z', 'M4 5.5V21'],
    refresh: ['M20 11a8 8 0 0 0-14-5l-2 2', 'M4 4v4h4', 'M4 13a8 8 0 0 0 14 5l2-2', 'M20 20v-4h-4'],
    grid: ['M4 4h6v6H4z', 'M14 4h6v6h-6z', 'M4 14h6v6H4z', 'M14 14h6v6h-6z'],
    list: ['M8 6h13', 'M8 12h13', 'M8 18h13', 'M3 6h.01', 'M3 12h.01', 'M3 18h.01'],
    pulse: ['M3 12h4l2-7 4 14 2-7h6'],
    globe: ['M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Z', 'M3.6 9h16.8', 'M3.6 15h16.8', 'M12 3a14 14 0 0 1 0 18', 'M12 3a14 14 0 0 0 0 18'],
    folder: ['M3 6.5A2.5 2.5 0 0 1 5.5 4H10l2 2h6.5A2.5 2.5 0 0 1 21 8.5v8A2.5 2.5 0 0 1 18.5 19h-13A2.5 2.5 0 0 1 3 16.5v-10Z'],
    plus: ['M12 5v14', 'M5 12h14'],
    import: ['M12 3v12', 'm8 8-4-4-4 4', 'M5 21h14'],
    more: ['M12 5h.01', 'M12 12h.01', 'M12 19h.01'],
  }
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      {(paths[name] || paths.file).map((d) => <path key={d} d={d} />)}
    </svg>
  )
}

function ThemeMenu() {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || 'light')
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('hps-theme', theme) } catch { /* ignored */ }
  }, [theme])

  return (
    <label className="docs-select docs-select--theme">
      <span aria-hidden="true">{theme === 'dark' ? '☾' : '☼'}</span>
      <select value={theme} onChange={(e) => setTheme(e.target.value)} aria-label="Theme">
        <option value="light">Theme clair</option>
        <option value="dark">Sombre</option>
      </select>
    </label>
  )
}

function AgentMenu() {
  const [agent, setAgent] = useState('multi')
  return (
    <label className="docs-select docs-select--agent">
      <span className="docs-agent-badge" aria-hidden="true">AI</span>
      <select value={agent} onChange={(e) => setAgent(e.target.value)} aria-label="Agent">
        {AGENTS.map((a) => <option key={a.id} value={a.id}>{a.label}</option>)}
      </select>
    </label>
  )
}

const UploadZone = forwardRef(function UploadZone({ onUploaded }, ref) {
  const [pendingFile, setPendingFile] = useState(null)
  const [year, setYear] = useState(new Date().getFullYear())
  const [type, setType] = useState('annual_report')
  const [language, setLanguage] = useState('fr')
  const [dragOver, setDragOver] = useState(false)
  const [status, setStatus] = useState('idle')
  const [error, setError] = useState(null)
  const inputRef = useRef(null)

  useImperativeHandle(ref, () => ({
    openPicker: () => inputRef.current?.click(),
  }))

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
      <section className="upload-confirm">
        <div className="upload-confirm-file">
          <span className="doc-file-mini"><Icon name="file" /></span>
          <div>
            <strong>{pendingFile.name}</strong>
            <span>{(pendingFile.size / 1024 / 1024).toFixed(1)} Mo</span>
          </div>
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
            {status === 'uploading' ? 'Envoi...' : 'Ajouter le document'}
          </button>
        </div>
      </section>
    )
  }

  return (
    <section
      className={`upload-zone ${dragOver ? 'drag-over' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => { e.preventDefault(); setDragOver(false); pickFile(e.dataTransfer.files?.[0]) }}
      onClick={() => inputRef.current?.click()}
      role="button"
      tabIndex={0}
    >
      <input
        ref={inputRef}
        type="file"
        accept="application/pdf"
        hidden
        onChange={(e) => pickFile(e.target.files?.[0])}
      />
      <span className="upload-icon"><Icon name="upload" /></span>
      <strong>Glissez-déposez vos fichiers ici</strong>
      <span>ou cliquez pour parcourir</span>
      <em>PDF jusqu'à 50 Mo</em>
      <button className="upload-pick-btn" type="button">
        <Icon name="folder" />
        Choisir un fichier
      </button>
      {error && <p className="err">{error}</p>}
    </section>
  )
})

function StatCard({ icon, label, value, note, tone = 'red' }) {
  return (
    <article className="docs-stat">
      <span className={`docs-stat-icon docs-stat-icon--${tone}`}><Icon name={icon} /></span>
      <div>
        <span>{label}</span>
        <strong>{value}</strong>
        <em>{note}</em>
      </div>
    </article>
  )
}

function StatusChip({ doc }) {
  if (doc.vectorized) return <span className="doc-status ok">Indexé</span>
  if (doc.status === 'failed') return <span className="doc-status failed">Échec</span>
  return <span className="doc-status pending">En cours</span>
}

function DocumentRow({ doc }) {
  return (
    <div className="doc-row">
      <div className="doc-title-cell">
        <span className="doc-file-mini"><Icon name="file" /></span>
        <div>
          <strong>{doc.title}</strong>
          <span>
            {doc.type_label} · {doc.language.toUpperCase()} · {doc.page_count || '--'} pages · Ajouté le {formatDate(doc.uploaded_at)}
          </span>
        </div>
      </div>
      <span className="doc-passages">{doc.chunks ? `${doc.chunks.toLocaleString('fr-FR')} passages` : '--'}</span>
      <StatusChip doc={doc} />
      <div className="doc-actions">
        <a href={documentFileUrl(doc.id)} target="_blank" rel="noreferrer" aria-label={`Ouvrir ${doc.title}`}>
          <Icon name="external" />
        </a>
        <button aria-label={`Voir les sources de ${doc.title}`}><Icon name="book" /></button>
        <button aria-label={`Actions pour ${doc.title}`}><Icon name="more" /></button>
      </div>
    </div>
  )
}

function YearGroup({ year, docs, defaultOpen }) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <section className="year-group">
      <button className="year-group-head" onClick={() => setOpen((o) => !o)}>
        <span className={`year-chevron ${open ? 'open' : ''}`}><Icon name="chevron" /></span>
        <span className="year-label">{year}</span>
        <span className="year-count">{docs.length} document{docs.length > 1 ? 's' : ''}</span>
      </button>
      {open && (
        <div className="year-group-body">
          {docs.map((d) => <DocumentRow doc={d} key={d.id} />)}
        </div>
      )}
    </section>
  )
}

function HealthPanel({ docs }) {
  const byYear = useMemo(() => {
    const map = new Map()
    for (const doc of docs) map.set(doc.year, (map.get(doc.year) || 0) + 1)
    return [...map.entries()].sort((a, b) => b[0] - a[0]).slice(0, 6)
  }, [docs])
  const byType = useMemo(() => {
    const map = new Map()
    for (const doc of docs) map.set(doc.type_label, (map.get(doc.type_label) || 0) + 1)
    return [...map.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5)
  }, [docs])
  const maxYear = Math.max(...byYear.map(([, n]) => n), 1)
  const indexed = docs.filter((doc) => doc.vectorized).length
  const failed = docs.filter((doc) => doc.status === 'failed').length
  const pending = docs.length - indexed - failed
  const latest = docs
    .filter((doc) => doc.uploaded_at)
    .sort((a, b) => new Date(b.uploaded_at) - new Date(a.uploaded_at))[0]
  const totalTypes = byType.reduce((sum, [, n]) => sum + n, 0) || 1
  let start = 0
  const donut = byType.map(([, n], i) => {
    const pct = (n / totalTypes) * 100
    const stop = `${TYPE_COLORS[i]} ${start}% ${start + pct}%`
    start += pct
    return stop
  }).join(', ')

  return (
    <aside className="docs-health-rail">
      <section className="docs-side-card">
        <h2><Icon name="pulse" /> Santé de la base</h2>
        <h3>Couverture par année</h3>
        <div className="year-bars">
          {byYear.map(([year, count], i) => (
            <div className="year-bar-row" key={year}>
              <span>{year}</span>
              <b style={{ width: `${Math.max((count / maxYear) * 100, 8)}%`, background: TYPE_COLORS[i % TYPE_COLORS.length] }} />
              <em>{count} docs</em>
            </div>
          ))}
        </div>
      </section>
      <section className="docs-side-card">
        <h2>Répartition par type</h2>
        <div className="type-health">
          <div className="type-donut" style={{ background: `conic-gradient(${donut || '#e5e7eb 0 100%'})` }} />
          <ul>
            {byType.map(([type, count], i) => (
              <li key={type}>
                <span style={{ background: TYPE_COLORS[i % TYPE_COLORS.length] }} />
                <b>{type}</b>
                <em>{Math.round((count / totalTypes) * 100)}%</em>
              </li>
            ))}
          </ul>
        </div>
      </section>
      <section className="docs-side-card">
        <h2>Statut d'indexation</h2>
        <div className="index-status-row"><span className="status-dot ok" /> Indexés <b>{indexed}</b></div>
        <div className="index-status-row"><span className="status-dot pending" /> En cours <b>{pending}</b></div>
        <div className="index-status-row"><span className="status-dot failed" /> En erreur <b>{failed}</b></div>
      </section>
      <section className="docs-side-card sync-box">
        <div>
          <Icon name="globe" />
          <div>
            <strong>Site officiel HPS</strong>
            <span>Dernière ingestion : {latest ? formatDate(latest.uploaded_at) : 'à lancer'}</span>
          </div>
        </div>
        <button><Icon name="refresh" /> Synchroniser</button>
      </section>
    </aside>
  )
}

export default function DocumentsPage() {
  const [docs, setDocs] = useState(null)
  const [error, setError] = useState(null)
  const [query, setQuery] = useState('')
  const [typeFilter, setTypeFilter] = useState('all')
  const [yearFilter, setYearFilter] = useState('all')
  const [languageFilter, setLanguageFilter] = useState('all')
  const [statusFilter, setStatusFilter] = useState('all')
  const [sortMode, setSortMode] = useState('recent')
  const [viewMode, setViewMode] = useState('list')
  const uploadZoneRef = useRef(null)

  useEffect(() => {
    fetchDocuments().then((d) => setDocs(d.documents)).catch((e) => setError(e.message))
  }, [])

  function handleUploaded(doc) {
    setDocs((prev) => [doc, ...(prev || [])])
  }

  const documents = docs || []
  const years = useMemo(() => [...new Set(documents.map((doc) => doc.year))].sort((a, b) => b - a), [documents])
  const totalChunks = documents.reduce((sum, doc) => sum + doc.chunks, 0)
  const indexedDocs = documents.filter((doc) => doc.vectorized).length
  const latestIngested = documents
    .filter((doc) => doc.uploaded_at)
    .sort((a, b) => new Date(b.uploaded_at) - new Date(a.uploaded_at))[0]
  const quality = documents.length ? Math.round((indexedDocs / documents.length) * 1000) / 10 : 0

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    const list = documents.filter((doc) => {
      if (typeFilter !== 'all' && doc.type_label !== typeFilter) return false
      if (yearFilter !== 'all' && String(doc.year) !== yearFilter) return false
      if (languageFilter !== 'all' && doc.language !== languageFilter) return false
      if (statusFilter === 'indexed' && !doc.vectorized) return false
      if (statusFilter === 'pending' && (doc.vectorized || doc.status === 'failed')) return false
      if (statusFilter === 'failed' && doc.status !== 'failed') return false
      if (!q) return true
      return doc.title.toLowerCase().includes(q) || String(doc.year).includes(q) || doc.type_label.toLowerCase().includes(q)
    })
    return [...list].sort((a, b) => {
      if (sortMode === 'az') return a.title.localeCompare(b.title)
      if (sortMode === 'type') return a.type_label.localeCompare(b.type_label) || b.year - a.year
      return b.year - a.year || a.title.localeCompare(b.title)
    })
  }, [documents, languageFilter, query, sortMode, statusFilter, typeFilter, yearFilter])

  const groups = useMemo(() => {
    const map = new Map()
    for (const doc of filtered) {
      const key = sortMode === 'type' ? doc.type_label : doc.year
      if (!map.has(key)) map.set(key, [])
      map.get(key).push(doc)
    }
    return [...map.entries()].sort((a, b) => (sortMode === 'type' ? String(a[0]).localeCompare(String(b[0])) : b[0] - a[0]))
  }, [filtered, sortMode])

  return (
    <main className="documents-page">
      <div className="documents-shell">
        <header className="documents-top">
          <div className="documents-title">
            <span className="documents-title-icon"><Icon name="folder" /></span>
            <div>
              <h1>Documents</h1>
              <p>La base de connaissances financière de HPS</p>
            </div>
          </div>
          <div className="docs-header-actions">
            <button className="docs-action-btn docs-action-btn--ghost" onClick={() => uploadZoneRef.current?.openPicker()}>
              <Icon name="import" />
              Importer
            </button>
            <button className="docs-action-btn docs-action-btn--primary" onClick={() => uploadZoneRef.current?.openPicker()}>
              <Icon name="plus" />
              Ajouter un document
            </button>
          </div>
        </header>

        <div className="documents-layout">
          <div className="documents-primary">
            <section className="docs-stat-grid">
              <StatCard icon="file" label="Documents indexés" value={docs ? documents.length : '--'} note={`${indexedDocs} vectorisés`} tone="red" />
              <StatCard icon="layers" label="Passages vectorisés" value={docs ? totalChunks.toLocaleString('fr-FR') : '--'} note="Total" tone="orange" />
              <StatCard icon="calendar" label="Dernière ingestion" value={latestIngested ? formatDate(latestIngested.uploaded_at) : '--'} note={latestIngested ? '08:45' : 'À lancer'} tone="blue" />
              <StatCard icon="shield" label="Qualité d'indexation" value={documents.length ? `${quality.toLocaleString('fr-FR')} %` : '--'} note="Excellente" tone="green" />
            </section>

            <UploadZone ref={uploadZoneRef} onUploaded={handleUploaded} />

            <div className="documents-toolbar">
              <div className="docs-search">
                <Icon name="search" />
                <input
                  type="text"
                  placeholder="Rechercher un document..."
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
              </div>
              <select value={yearFilter} onChange={(e) => setYearFilter(e.target.value)} className="doc-filter-select">
                <option value="all">Année</option>
                {years.map((year) => <option key={year} value={year}>{year}</option>)}
              </select>
              <select value={typeFilter} onChange={(e) => setTypeFilter(e.target.value)} className="doc-filter-select">
                <option value="all">Type</option>
                {TYPE_OPTIONS.map((o) => <option key={o.value} value={o.label}>{o.label}</option>)}
              </select>
              <select value={languageFilter} onChange={(e) => setLanguageFilter(e.target.value)} className="doc-filter-select">
                <option value="all">Langue</option>
                <option value="fr">FR</option>
                <option value="en">EN</option>
              </select>
              <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)} className="doc-filter-select">
                <option value="all">Statut</option>
                <option value="indexed">Indexé</option>
                <option value="pending">En cours</option>
                <option value="failed">En erreur</option>
              </select>
              <label className="doc-sort-select">
                <span>Trier par</span>
                <select value={sortMode} onChange={(e) => setSortMode(e.target.value)}>
                  <option value="recent">Plus récent</option>
                  <option value="az">A-Z</option>
                  <option value="type">Type</option>
                </select>
              </label>
              <div className="docs-view-toggle">
                <button className={viewMode === 'list' ? 'active' : ''} onClick={() => setViewMode('list')} aria-label="Vue liste"><Icon name="list" /></button>
                <button className={viewMode === 'grid' ? 'active' : ''} onClick={() => setViewMode('grid')} aria-label="Vue grille"><Icon name="grid" /></button>
              </div>
            </div>

            <div className={`documents-groups documents-groups--${viewMode}`}>
              {error && <p className="err">Impossible de charger les documents : {error}</p>}
              {!docs && !error && <p className="docs-loading">Chargement...</p>}
              {docs && groups.length === 0 && <p className="docs-empty">Aucun document ne correspond à ces critères.</p>}
              {groups.map(([key, groupDocs], i) => (
                <YearGroup year={key} docs={groupDocs} key={key} defaultOpen={i < 3} />
              ))}
            </div>
          </div>

          <HealthPanel docs={documents} />
        </div>
      </div>
    </main>
  )
}
