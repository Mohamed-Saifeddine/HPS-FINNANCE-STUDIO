import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { askAgent, exportReport as exportReportFile, generateReportDraft } from '../api.js'
import EvidencePanel from '../components/EvidencePanel.jsx'

const POPULAR_QUESTIONS = [
  { icon: 'bars', text: "Quel était le chiffre d'affaires de HPS en 2024 ?" },
  { icon: 'trend', text: "Compare le chiffre d'affaires et le résultat net de HPS entre 2019 et 2024, avec la croissance et le CAGR." },
  { icon: 'leaf', text: 'Quelle est la stratégie RSE de HPS ?' },
  { icon: 'document', text: "Résume l'exercice 2024 : chiffres clés et faits marquants." },
]

let nextTurnId = 1

function formatTime(date) {
  return date.toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })
}

function ChatIcon({ name }) {
  const paths = {
    bars: ['M5 20V10', 'M12 20V4', 'M19 20v-7'],
    trend: ['m4 17 6-6 4 4 6-8', 'M15 7h5v5'],
    leaf: ['M20 4C11 4 5 9 5 17c0 2 1 3 3 3 8 0 12-7 12-16Z', 'M5 19c4-5 8-7 13-9'],
    document: ['M7 3h7l4 4v14H7z', 'M14 3v5h5', 'M9 13h6', 'M9 17h5'],
    send: ['m22 2-7 20-4-9-9-4Z', 'M22 2 11 13'],
    arrow: ['M5 12h14', 'm13 6 6 6-6 6'],
    lock: ['M7 11V8a5 5 0 0 1 10 0v3', 'M5 11h14v10H5z', 'M12 15v2'],
    stop: ['M7 7h10v10H7z'],
  }
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      {(paths[name] || paths.document).map((path) => <path key={path} d={path} />)}
    </svg>
  )
}

const EVIDENCE_STOP_WORDS = new Set([
  'avec', 'dans', 'cette', 'entre', 'pour', 'plus', 'moins', 'avait', 'était',
  'sont', 'dont', 'ainsi', 'selon', 'rapport', 'année', 'annee', 'hps',
])

function evidenceWords(value) {
  return String(value || '')
    .toLocaleLowerCase('fr-FR')
    .normalize('NFD').replace(/[\u0300-\u036f]/g, '')
    .match(/[a-z0-9]{4,}/g)?.filter((word) => !EVIDENCE_STOP_WORDS.has(word)) || []
}

function evidenceScore(text, source) {
  const words = new Set(evidenceWords(text))
  const sourceWords = evidenceWords(`${source?.quote || ''} ${source?.section || ''}`)
  return sourceWords.reduce((score, word) => score + (words.has(word) ? 1 : 0), 0)
}

function bestEvidenceIndex(text, sources) {
  let bestIndex = -1
  let bestScore = 1
  ;(sources || []).forEach((source, index) => {
    const score = evidenceScore(text, source)
    if (score > bestScore) {
      bestIndex = index
      bestScore = score
    }
  })
  return bestIndex
}

function nodeText(children) {
  return Array.isArray(children)
    ? children.map(nodeText).join('')
    : typeof children === 'string' || typeof children === 'number'
      ? String(children)
      : children?.props?.children
        ? nodeText(children.props.children)
        : ''
}

function EvidenceParagraph({ children, sources, onSelect }) {
  const text = nodeText(children)
  const index = bestEvidenceIndex(text, sources)
  if (index < 0) return <p>{children}</p>
  const source = sources[index]
  return (
    <p>
      <button
        type="button"
        className="evidence-highlight"
        onClick={() => onSelect(sourceKey(source))}
        title="Afficher la preuve de cette affirmation"
      >
        <span>{children}</span>
        <span className="evidence-highlight-number">{index + 1}</span>
      </button>
    </p>
  )
}

function Timer({ onStop }) {
  const [s, setS] = useState(0)
  const [expanded, setExpanded] = useState(false)
  useEffect(() => {
    const id = setInterval(() => setS((v) => v + 1), 1000)
    return () => clearInterval(id)
  }, [])
  const phases = [
    'Analyse de la demande',
    'Recherche dans les rapports',
    'Vérification des preuves',
    'Préparation de la réponse',
  ]
  const phaseIndex = Math.min(Math.floor(s / 4), phases.length - 1)
  return (
    <div className="loading-response" role="status" aria-live="polite">
      <div className="loading-response-row">
        <span className="spin" aria-hidden="true" />
        <span className="loading-response-label">{phases[phaseIndex]}…</span>
        <span className="loading-response-time">{s}s</span>
        <button
          type="button"
          className="loading-stop"
          onClick={onStop}
          aria-label="Arrêter la génération"
          title="Arrêter la génération"
        >
          <ChatIcon name="stop" />
        </button>
      </div>
      <button
        type="button"
        className="loading-details-toggle"
        onClick={() => setExpanded((value) => !value)}
        aria-expanded={expanded}
      >
        <span className={`loading-chevron ${expanded ? 'is-open' : ''}`} aria-hidden="true">⌄</span>
        {expanded ? 'Masquer les étapes' : 'Afficher les étapes'}
      </button>
      {expanded && (
        <div className="loading-details">
          {phases.map((phase, index) => (
            <div key={phase} className={index <= phaseIndex ? 'is-active' : ''}>
              <span aria-hidden="true">{index < phaseIndex ? '✓' : index === phaseIndex ? '•' : '○'}</span>
              {phase}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function uniqueSourceCount(sources) {
  const seen = new Set()
  for (const source of sources || []) seen.add(sourceKey(source))
  return seen.size
}

function sourceKey(source) {
  if (!source) return null
  return `${source.document_id ?? source.source ?? 'source'}-${source.page ?? 'sans-page'}`
}

function dedupeSources(sources) {
  const priority = { verified: 3, partial: 2, candidate: 1, rejected: 0 }
  const selected = new Map()
  for (const source of sources || []) {
    const key = sourceKey(source)
    const status = source.evidence_status || (source.verified ? 'verified' : 'partial')
    const current = selected.get(key)
    const currentStatus = current?.evidence_status || (current?.verified ? 'verified' : 'partial')
    if (!current || (priority[status] || 0) > (priority[currentStatus] || 0)) selected.set(key, source)
  }
  return [...selected.values()]
}

function sourceStatus(source) {
  return source.evidence_status || (source.verified ? 'verified' : 'partial')
}

function sourceStatusLabel(source) {
  const labels = {
    verified: 'vérifiée',
    partial: 'preuve partielle',
    candidate: 'source candidate',
    rejected: 'source rejetée',
  }
  return labels[sourceStatus(source)] || 'source candidate'
}

const CHART_CHOICE_ANSWER_RE = /(quel(?:le)?\s+(?:type|couleur)|quelle\s+couleur|souhaites-tu|souhaitez-vous)[\s\S]{0,120}(graphique|graphe|courbe|barres?|camembert|diagramme|couleur)/i

function needsChartPicker(turn) {
  return Boolean(turn.chart_choice_needed || CHART_CHOICE_ANSWER_RE.test(turn.answer || ''))
}

// Purely illustrative palette for the type-preview thumbnails — NOT the color
// the user will pick next (that's the separate swatch row below).
const PREVIEW_COLORS = ['#7047eb', '#4f7df1', '#3ba4f4', '#8b5cf6', '#64748b']
const PREVIEW_POINTS = '8,45 32,32 56,20 80,38 104,15'

function BarsPreview() {
  const heights = [28, 34, 41, 48, 36]
  return (
    <svg viewBox="0 0 130 60" className="chart-type-preview" aria-hidden="true">
      {heights.map((h, i) => (
        <rect key={i} x={9 + i * 25} y={58 - h} width="17" height={h} rx="2" fill={PREVIEW_COLORS[i]} />
      ))}
    </svg>
  )
}
function BarsHorizontalPreview() {
  const widths = [70, 95, 55, 110, 80]
  return (
    <svg viewBox="0 0 130 60" className="chart-type-preview" aria-hidden="true">
      {widths.map((w, i) => (
        <rect key={i} x="4" y={5 + i * 11} width={w} height="8" rx="2" fill={PREVIEW_COLORS[i]} />
      ))}
    </svg>
  )
}
function LinePreview() {
  return (
    <svg viewBox="0 0 112 60" className="chart-type-preview" aria-hidden="true">
      <polyline points={PREVIEW_POINTS} fill="none" stroke="#4f7df1" strokeWidth="2.5" />
      {PREVIEW_POINTS.split(' ').map((p, i) => {
        const [x, y] = p.split(',')
        return <circle key={i} cx={x} cy={y} r="3.5" fill="#4f7df1" />
      })}
    </svg>
  )
}
function PiePreview() {
  const bg = `conic-gradient(${PREVIEW_COLORS[0]} 0% 32%, ${PREVIEW_COLORS[1]} 32% 55%, `
    + `${PREVIEW_COLORS[2]} 55% 72%, ${PREVIEW_COLORS[3]} 72% 88%, ${PREVIEW_COLORS[4]} 88% 100%)`
  return <div className="chart-type-preview chart-type-preview--pie" style={{ background: bg }} aria-hidden="true" />
}
function AreaPreview() {
  return (
    <svg viewBox="0 0 112 60" className="chart-type-preview" aria-hidden="true">
      <polygon points={`8,58 ${PREVIEW_POINTS} 104,58`} fill="#7047eb" opacity="0.25" />
      <polyline points={PREVIEW_POINTS} fill="none" stroke="#7047eb" strokeWidth="2.5" />
    </svg>
  )
}

// Must mirror _NAMED_COLORS and the bar/line/pie/area types in tools.py
// exactly — a swatch/preview here is a promise of what the PNG will actually use.
const CHART_TYPES = [
  { id: 'bar', label: 'Barres', desc: 'Comparez les valeurs entre chaque année avec des barres verticales.', Preview: BarsPreview },
  { id: 'bar_horizontal', label: 'Barres horizontales', desc: 'Idéal pour des catégories aux noms longs, plus faciles à lire à l\'horizontale.', Preview: BarsHorizontalPreview },
  { id: 'line', label: 'Courbe', desc: "Montrez l'évolution et la tendance des chiffres dans le temps.", Preview: LinePreview },
  { id: 'pie', label: 'Camembert', desc: 'Visualisez la part de chaque année dans le total.', Preview: PiePreview },
  { id: 'area', label: 'Aire', desc: 'Soulignez l\'évolution avec une zone colorée sous la courbe.', Preview: AreaPreview },
]
const CHART_COLORS = [
  { id: 'rouge', hex: '#c8102e' }, { id: 'bleu', hex: '#1f4c73' },
  { id: 'vert', hex: '#2b7a4b' }, { id: 'orange', hex: '#d9822b' },
  { id: 'violet', hex: '#6b4ba1' }, { id: 'gris', hex: '#5a6270' },
  { id: 'noir', hex: '#14171b' }, { id: 'jaune', hex: '#d4a017' },
  { id: 'turquoise', hex: '#1f9d8a' },
]

function ChartPicker({ onChoose, onChange, seriesCount = 1, seriesLabels = [], embedded = false, compact = false, initialType = null, initialColors = [] }) {
  const [type, setType] = useState(initialType)
  const [colors, setColors] = useState(initialColors)
  const [activeColorIndex, setActiveColorIndex] = useState(0)
  const needsPerValueColors = type === 'bar' || type === 'bar_horizontal' || type === 'pie'
  const colorCount = needsPerValueColors ? Math.max(1, seriesCount) : 1
  const currentColor = colors[activeColorIndex]

  useEffect(() => {
    if (embedded && type && colors.length >= colorCount && !colors.slice(0, colorCount).some((color) => !color)) {
      onChange?.(type, colors.slice(0, colorCount))
    }
  }, [colorCount, colors, embedded, onChange, type])

  function chooseColor(color) {
    setColors((previous) => {
      const next = [...previous]
      next[activeColorIndex] = color
      return next
    })
  }

  function chooseChart() {
    if (!type || colors.length < colorCount || colors.some((color) => !color)) return
    onChoose(type, colors.slice(0, colorCount))
  }

  return (
    <div className={`chart-picker ${compact ? 'chart-picker--compact' : ''}`}>
      <p className="chart-picker-label">Type de graphique</p>
      <div className="chart-type-grid">
        {CHART_TYPES.map((t) => {
          const Preview = t.Preview
          const isSelected = type === t.id
          return (
            <button
              key={t.id}
              className={`chart-type-card ${isSelected ? 'selected' : ''}`}
              onClick={() => setType(t.id)}
            >
              {isSelected && <span className="chart-type-check" aria-hidden="true">✓</span>}
              <span className="chart-type-card-title">{t.label}</span>
              <Preview />
              <span className="chart-type-card-desc">{t.desc}</span>
            </button>
          )
        })}
      </div>
      <p className="chart-picker-label">
        {colorCount > 1 ? `Couleurs — une par série (${colorCount})` : 'Couleur'}
      </p>
      {colorCount > 1 && (
        <div className="chart-color-targets">
          {Array.from({ length: colorCount }, (_, index) => (
            <button
              key={index}
              className={`chart-color-target ${activeColorIndex === index ? 'selected' : ''}`}
              onClick={() => setActiveColorIndex(index)}
            >
              <span
                className="chart-color-target-dot"
                style={{ backgroundColor: colors[index] ? (CHART_COLORS.find((c) => c.id === colors[index])?.hex || '#d1d5db') : '#d1d5db' }}
              />
              {seriesLabels[index] || `Année ${index + 1}`}
            </button>
          ))}
        </div>
      )}
      <div className="chart-picker-row">
        {CHART_COLORS.map((c) => (
          <button
            key={c.id}
            className={`chart-color-swatch ${currentColor === c.id ? 'selected' : ''}`}
            style={{ backgroundColor: c.hex }}
            title={c.id}
            aria-label={c.id}
            onClick={() => chooseColor(c.id)}
          />
        ))}
      </div>
      {!embedded && (
        <button
          className="chart-picker-confirm"
          disabled={!type || colors.length < colorCount || colors.some((color) => !color)}
          onClick={chooseChart}
        >
          Générer le graphique
        </button>
      )}
    </div>
  )
}

// Chart images embedded by the agent should enlarge on click, like any chat
// image viewer — native right-click "Save image as" already works on a plain
// <img>, so no separate download button is needed.
function MarkdownImage({ onImageClick, ...props }) {
  return (
    <img
      {...props}
      className="markdown-chart-img"
      onClick={() => onImageClick(props.src)}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') onImageClick(props.src) }}
    />
  )
}

function Lightbox({ src, onClose, alt = 'Image agrandie' }) {
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  return (
    <div className="lightbox-backdrop" onClick={onClose}>
      <button className="lightbox-close" onClick={onClose} aria-label="Fermer">×</button>
      <img src={src} className="lightbox-img" alt={alt} onClick={(e) => e.stopPropagation()} />
    </div>
  )
}

function SourcePreviewStrip({ sources, onSelect }) {
  const items = dedupeSources(sources).slice(0, 3)
  if (items.length === 0) return null

  return (
    <div className="source-preview-strip" aria-label="Sources de la réponse">
      {items.map((source) => (
        <button
          key={sourceKey(source)}
          className="source-preview-card"
          onClick={() => onSelect(sourceKey(source))}
        >
          <span className="evidence-pdf-icon" aria-hidden="true">PDF</span>
          <span className="source-preview-copy">
            <strong className="source-preview-title">
              {source.source || `Document ${source.document_id}`}{source.page ? `, page ${source.page}` : ''}
            </strong>
            <span className="source-preview-meta">
              {source.year ? `${source.year} · ` : ''}{sourceStatusLabel(source)}
            </span>
          </span>
          <span className={`source-preview-status source-preview-status--${sourceStatus(source)}`}>
            {sourceStatus(source) === 'verified' ? 'Aperçu' : 'Consulter'}
          </span>
        </button>
      ))}
    </div>
  )
}

function ReportConfigurator({ plan, busy, onGenerate }) {
  const initial = plan?.options || {}
  const [format, setFormat] = useState(initial.format || 'pdf')
  const [sections, setSections] = useState(
    (plan?.sections || []).filter((item) => item.selected).map((item) => item.id),
  )
  const [customSections, setCustomSections] = useState([])
  const [customTitle, setCustomTitle] = useState('')
  const [customInstructions, setCustomInstructions] = useState('')
  const chartSelection = useRef({
    type: plan?.chart?.default_type || 'bar',
    colors: plan?.chart?.default_colors || ['violet', 'bleu', 'turquoise', 'orange'],
  })
  const toggleSection = (id) => setSections((current) => {
    const next = current.includes(id) ? current.filter((item) => item !== id) : [...current, id]
    return next
  })
  const addCustomSection = () => {
    const title = customTitle.trim()
    const instructions = customInstructions.trim()
    if (!title || !instructions) return
    setCustomSections((current) => [...current, { id: `custom_${Date.now()}`, title, instructions }])
    setCustomTitle('')
    setCustomInstructions('')
  }
  return (
    <section className="report-config" aria-label="Configuration du rapport">
      <header>
        <div>
          <span className="report-config-kicker">Préparation du rapport · Validation humaine</span>
          <h3>{plan?.title || 'Rapport financier HPS'}</h3>
          <p>Sélectionnez le contenu. L'analyse détaillée, les tableaux et les graphiques seront générés ensemble à l'étape suivante.</p>
        </div>
        <span className="report-config-status">1 / 2</span>
      </header>
      <div className="report-config-block report-format-block">
        <div>
          <strong>Format de livraison</strong>
          <p>Le rapport sera toujours rédigé en version détaillée.</p>
        </div>
        <div className="report-format-options" role="group" aria-label="Format du rapport">
          {[['pdf', 'PDF'], ['word', 'Word'], ['markdown', 'Markdown']].map(([id, label]) => (
            <button key={id} className={format === id ? 'active' : ''} onClick={() => setFormat(id)}>{label}</button>
          ))}
        </div>
      </div>
      <div className="report-config-block">
        <div className="report-section-heading">
          <div><strong>Contenu du rapport</strong><p>Toutes les sections peuvent être sélectionnées. Les limites documentaires seront indiquées sans bloquer le rapport.</p></div>
          <span>{sections.length + customSections.length} section{sections.length + customSections.length > 1 ? 's' : ''}</span>
        </div>
        <div className="report-section-grid">
          {(plan?.sections || []).map((item) => (
            <label key={item.id}>
              <input type="checkbox" checked={sections.includes(item.id)} onChange={() => toggleSection(item.id)} />
              <span><strong>{item.label}</strong>{item.description && <small>{item.description}</small>}</span>
            </label>
          ))}
        </div>
      </div>
      <div className="report-config-block report-custom-section">
        <div className="report-section-heading">
          <div><strong>Ajouter une section personnalisée</strong><p>Donnez un titre et précisez exactement ce que cette partie doit expliquer.</p></div>
        </div>
        <div className="report-custom-fields">
          <label>Titre de la section<input value={customTitle} onChange={(e) => setCustomTitle(e.target.value)} placeholder="Ex. Priorités pour 2026" /></label>
          <label>Contenu attendu<textarea value={customInstructions} onChange={(e) => setCustomInstructions(e.target.value)} placeholder="Ex. Expliquer les tendances importantes, les risques et les décisions à surveiller, uniquement à partir des preuves disponibles." /></label>
          <button disabled={!customTitle.trim() || !customInstructions.trim()} onClick={addCustomSection}>Ajouter la section</button>
        </div>
        {customSections.length > 0 && <div className="report-custom-list">{customSections.map((item) => (
          <div key={item.id}><span><strong>{item.title}</strong><small>{item.instructions}</small></span><button aria-label={`Supprimer ${item.title}`} onClick={() => setCustomSections((current) => current.filter((section) => section.id !== item.id))}>×</button></div>
        ))}</div>}
      </div>
      {sections.includes('charts') && plan?.chart?.available && (
        <div className="report-config-block report-chart-block">
          <div className="report-chart-heading">
            <strong>Graphiques à intégrer</strong>
            <p>Choisissez seulement la présentation. Aucun graphique n'est généré avant de continuer.</p>
          </div>
          <ChartPicker
            embedded
            compact
            seriesCount={Math.max(1, plan.chart.series_labels?.length || 1)}
            seriesLabels={plan.chart.series_labels || []}
            initialType={chartSelection.current.type}
            initialColors={chartSelection.current.colors}
            onChange={(type, colors) => { chartSelection.current = { type, colors } }}
          />
        </div>
      )}
      <div className="report-config-footer">
        <div className="report-next-copy">
          <strong>Étape suivante</strong>
          <span>Génération du brouillon détaillé pour relecture avant l'export final.</span>
        </div>
        <button className="report-generate-btn" disabled={busy || sections.length === 0} onClick={() => onGenerate({
          detail_level: 'detaille', writing_style: 'analytique', format, sections, custom_sections: customSections,
          include_sources: sections.includes('traceability'), include_explainability: sections.includes('explainability'), include_unverified_data: false,
          include_charts: sections.includes('charts'), chart_type: chartSelection.current.type,
          chart_colors: chartSelection.current.colors,
        })}>
          {busy ? 'Préparation du brouillon…' : <>Continuer <span aria-hidden="true">→</span></>}
        </button>
      </div>
    </section>
  )
}

function Answer({ turn, evidenceOpen, onToggleEvidence, onSourceSelect, onChartChoice, onImageClick, onExportReport, onGenerateReport, reportExporting, reportGenerating, onStop }) {
  if (turn.loading) return <Timer onStop={onStop} />
  if (turn.error) return <div className="err">Erreur : {turn.error}</div>
  const sourceCount = uniqueSourceCount(turn.sources)
  const isReportDraft = Boolean(turn.report_draft || turn.tools?.some((t) => t.name === 'financial_report_generator'))
  const reportFormat = turn.report_configuration?.options?.format || 'pdf'
  const reportFormatLabel = { pdf: 'PDF', word: 'Word', markdown: 'Markdown' }[reportFormat] || 'fichier'
  return (
    <>
      <div className="markdown">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={{
            img: (props) => <MarkdownImage {...props} onImageClick={onImageClick} />,
            p: ({ children }) => (
              <EvidenceParagraph sources={dedupeSources(turn.sources)} onSelect={onSourceSelect}>
                {children}
              </EvidenceParagraph>
            ),
          }}
        >
          {turn.answer}
        </ReactMarkdown>
      </div>
      {turn.report_plan_pending && turn.report_plan && (
        <ReportConfigurator plan={turn.report_plan} busy={reportGenerating} onGenerate={(configuration) => onGenerateReport?.(turn, configuration)} />
      )}
      {turn.report_generation_error && <p className="report-export-error">{turn.report_generation_error}</p>}
      {sourceCount > 0 && <SourcePreviewStrip sources={turn.sources} onSelect={onSourceSelect} />}
      {isReportDraft && (
        <div className="report-actions">
          <button
            className="report-export-btn"
            onClick={() => onExportReport?.(turn)}
            disabled={reportExporting}
          >
            {reportExporting ? 'Export en cours…' : `Valider et exporter en ${reportFormatLabel}`}
          </button>
          {(turn.report_file_url || turn.report_pdf_url) && (
            <a className="report-download-link" href={turn.report_file_url || turn.report_pdf_url} target="_blank" rel="noreferrer">
              Ouvrir le rapport {reportFormatLabel}
            </a>
          )}
          {turn.report_export_error && <span className="report-export-error">{turn.report_export_error}</span>}
        </div>
      )}
      {!isReportDraft && !turn.report_plan_pending && !turn.report_plan && !turn.report_configuration && needsChartPicker(turn) && onChartChoice && (
        <ChartPicker
          seriesCount={turn.chart_series_count || 1}
          seriesLabels={turn.chart_series_labels || []}
          onChoose={(type, colors) => {
            const typeLabel = CHART_TYPES.find((t) => t.id === type).label
            const colorText = colors.length > 1 ? `couleurs ${colors.join(', ')}` : `couleur ${colors[0]}`
            onChartChoice(`Je veux un graphique en ${typeLabel.toLowerCase()}, ${colorText}.`)
          }}
        />
      )}
      <div className="bubble-foot">
        <span className="bubble-time">{formatTime(turn.at)} · {turn.elapsed}s</span>
        {turn.tools?.length > 0 && (
          <span className="tools">
            {turn.tools.map((t, i) => <span key={i} className="tool">{t.name}</span>)}
          </span>
        )}
        {sourceCount > 0 && (
          <button className={`evidence-trigger ${evidenceOpen ? 'active' : ''}`} onClick={onToggleEvidence}>
            <span aria-hidden="true">📎</span> Voir {sourceCount} source{sourceCount > 1 ? 's' : ''}
          </button>
        )}
      </div>
    </>
  )
}

function Composer({ question, setQuestion, busy, onSubmit, onStop, autoFocus, compact = false }) {
  function onKey(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      if (!busy) onSubmit()
    }
  }
  return (
    <div className={`composer-box ${compact ? 'composer-box--compact' : ''}`}>
      <textarea
        autoFocus={autoFocus}
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        onKeyDown={onKey}
        placeholder="Posez votre question… (Entrée pour envoyer · Maj+Entrée pour une nouvelle ligne)"
        rows={compact ? 1 : 2}
      />
      <div className="composer-controls">
        <button
          className={`submit-btn ${busy ? 'submit-btn--stop' : ''}`}
          onClick={() => (busy ? onStop?.() : onSubmit())}
          disabled={!busy && !question.trim()}
          aria-label={busy ? 'Arrêter la génération' : 'Envoyer la question'}
        >
          <ChatIcon name={busy ? 'stop' : (compact ? 'send' : 'arrow')} />
          <span>{busy ? 'Arrêter' : (compact ? 'Envoyer' : 'Demander')}</span>
        </button>
      </div>
    </div>
  )
}

// How many previous Q/A turns to send back to the agent as conversation context.
const MAX_HISTORY_TURNS = 6
const MAX_HISTORY_ANSWER_CHARS = 2400

function buildHistory(turns) {
  return turns
    .filter((t) => !t.loading && !t.error && t.answer)
    .slice(0, MAX_HISTORY_TURNS)
    .reverse()
    .flatMap((t) => [
      { role: 'user', content: t.question },
      {
        role: 'assistant',
        content: t.answer.slice(0, MAX_HISTORY_ANSWER_CHARS),
        sources: t.sources || [],
      },
    ])
}

// Turns loaded from a past conversation carry a real DB id (a plain number);
// give freshly-typed turns a distinguishable string id so the two schemes
// can never collide if the user keeps chatting inside a reopened conversation.
let nextLocalId = 1

export default function ChatPage({ conversationId, loadedTurns, loadKey, prefill, onConversationStarted, onTurnCompleted, theme, setTheme }) {
  const [question, setQuestion] = useState('')
  const [turns, setTurns] = useState([])
  const [activeConversationId, setActiveConversationId] = useState(conversationId)
  const [evidenceForId, setEvidenceForId] = useState(null)
  const [evidenceSourceKey, setEvidenceSourceKey] = useState(null)
  const [lightboxSrc, setLightboxSrc] = useState(null)
  const [exportingReportId, setExportingReportId] = useState(null)
  const [generatingReportId, setGeneratingReportId] = useState(null)
  const abortRef = useRef(null)
  const busy = turns.some((t) => t.loading)
  const started = turns.length > 0
  const feedRef = useRef(null)

  // Fires on "Nouvelle conversation" (loadedTurns=[]) and on picking a past
  // conversation from the sidebar (loadedTurns = its full history) — loadKey
  // guarantees this re-runs even if the same conversation is reselected.
  useEffect(() => {
    setTurns(loadedTurns.map((t) => ({ ...t, at: new Date(t.at) })))
    setActiveConversationId(conversationId)
    setEvidenceForId(null)
    setEvidenceSourceKey(null)
    setQuestion('')
  }, [loadKey]) // eslint-disable-line react-hooks/exhaustive-deps

  // A chip clicked on Home lands here as pre-filled composer text (never
  // auto-submitted — same convention as the existing example chips, which
  // only fill the box and let the user hit "Demander" themselves).
  useEffect(() => {
    if (prefill?.text) setQuestion(prefill.text)
  }, [prefill?.key]) // eslint-disable-line react-hooks/exhaustive-deps

  async function submit(overrideText) {
    const q = (overrideText ?? question).trim()
    if (!q || busy) return
    const history = buildHistory(turns)
    const turn = { id: `local-${nextLocalId++}`, question: q, agent: 'multi', loading: true, at: new Date() }
    setTurns((prev) => [turn, ...prev])
    setQuestion('')
    const controller = new AbortController()
    abortRef.current = controller
    let data
    try {
      data = await askAgent(q, 'multi', history, activeConversationId, controller.signal)
    } catch (error) {
      if (error.name === 'AbortError') {
        setTurns((prev) => prev.map((t) => (
          t.id === turn.id ? { ...t, loading: false, stopped: true, answer: 'Génération arrêtée.', elapsed: 0 } : t
        )))
        return
      }
      data = { error: error.message || 'Erreur réseau', elapsed: 0 }
    } finally {
      if (abortRef.current === controller) abortRef.current = null
    }
    setTurns((prev) => prev.map((t) => (t.id === turn.id ? { ...t, loading: false, at: new Date(), ...data } : t)))
    if (data?.conversation_id && data.conversation_id !== activeConversationId) {
      setActiveConversationId(data.conversation_id)
      onConversationStarted?.(data.conversation_id)
    } else {
      onTurnCompleted?.()
    }
  }

  function stopGeneration() {
    abortRef.current?.abort()
  }

  async function exportReport(turn) {
    if (!activeConversationId || exportingReportId) return
    setExportingReportId(turn.id)
    try {
      const data = await exportReportFile(activeConversationId, turn.interaction_id || (Number.isInteger(turn.id) ? turn.id : null))
      setTurns((prev) => prev.map((t) => (
        t.id === turn.id ? { ...t, report_file_url: data.url, report_pdf_url: data.url, report_filename: data.filename } : t
      )))
      onTurnCompleted?.()
    } catch (error) {
      setTurns((prev) => prev.map((t) => (
        t.id === turn.id ? { ...t, report_export_error: error.message || 'Export du rapport impossible' } : t
      )))
    } finally {
      setExportingReportId(null)
    }
  }

  async function generateReport(turn, configuration) {
    if (!activeConversationId || generatingReportId) return
    setGeneratingReportId(turn.id)
    try {
      const data = await generateReportDraft(
        activeConversationId,
        turn.interaction_id || (Number.isInteger(turn.id) ? turn.id : null),
        configuration,
      )
      setTurns((prev) => prev.map((item) => (
        item.id === turn.id ? { ...item, ...data, id: data.interaction_id || item.id, at: new Date(), report_plan_pending: false } : item
      )))
      onTurnCompleted?.()
    } catch (error) {
      setTurns((prev) => prev.map((item) => (
        item.id === turn.id ? { ...item, report_generation_error: error.message || 'Génération impossible' } : item
      )))
    } finally {
      setGeneratingReportId(null)
    }
  }

  const evidenceTurn = turns.find((t) => t.id === evidenceForId)

  return (
    <div className={`chat-page ${started ? 'chat-page--active' : 'chat-page--empty'}`}>
      <div className="chat-main">
        <div className="chat-topbar">
          <label className="chat-theme-control">
            <span aria-hidden="true">{theme === 'dark' ? '☾' : '☼'}</span>
            <select value={theme} onChange={(e) => setTheme(e.target.value)} aria-label="Theme">
              <option value="light">Theme clair</option>
              <option value="dark">Sombre</option>
            </select>
          </label>
        </div>
        {!started && (
          <div className="chat-hero">
            <h1>Bonjour !</h1>
            <span className="chat-title-mark" />
            <p>
              Posez vos questions sur les rapports, performances et indicateurs de HPS.<br />
              L'assistant s'appuie sur des documents indexés pour répondre avec des sources vérifiables.
            </p>
            <Composer
              question={question} setQuestion={setQuestion}
              busy={busy} onSubmit={submit} onStop={stopGeneration} autoFocus
            />
            <section className="popular-questions">
              <h2>Questions populaires</h2>
              <div className="popular-question-grid">
                {POPULAR_QUESTIONS.map((item) => (
                  <button key={item.text} className="popular-question-card" onClick={() => setQuestion(item.text)}>
                    <span className="popular-question-icon"><ChatIcon name={item.icon} /></span>
                    <strong>{item.text}</strong>
                    <span className="popular-question-arrow" aria-hidden="true">→</span>
                  </button>
                ))}
              </div>
            </section>
            <p className="chat-security"><ChatIcon name="lock" /> Sécurisé. Privé. 100% local.</p>
          </div>
        )}

        {started && (
          <>
            <div className="feed" ref={feedRef}>
              {[...turns].reverse().map((turn) => (
                <article className="turn" key={turn.id}>
                  <div className="msg msg-user">
                    <div className="msg-bubble">
                      {turn.question}
                      <span className="bubble-time bubble-time--user">{formatTime(turn.at)}</span>
                    </div>
                  </div>
                  <div className="msg msg-assistant">
                    <div className={`msg-bubble msg-bubble-ai ${turn.report_plan_pending || turn.report_draft ? 'msg-bubble-ai--report' : ''}`}>
                      <Answer
                        turn={turn}
                        evidenceOpen={evidenceForId === turn.id}
                        onToggleEvidence={() => {
                          const closing = evidenceForId === turn.id
                          setEvidenceForId(closing ? null : turn.id)
                          if (!closing) setEvidenceSourceKey(sourceKey(dedupeSources(turn.sources)[0]))
                        }}
                        onSourceSelect={(key) => {
                          setEvidenceForId(turn.id)
                          setEvidenceSourceKey(key)
                        }}
                        onChartChoice={!busy && turns[0]?.id === turn.id ? submit : null}
                        onImageClick={setLightboxSrc}
                        onExportReport={exportReport}
                        onGenerateReport={generateReport}
                        reportExporting={exportingReportId === turn.id}
                        reportGenerating={generatingReportId === turn.id}
                        onStop={stopGeneration}
                      />
                    </div>
                  </div>
                </article>
              ))}
            </div>

            <div className="composer composer--docked">
              <Composer question={question} setQuestion={setQuestion} busy={busy} onSubmit={submit} onStop={stopGeneration} compact />
            </div>
          </>
        )}
      </div>

      {evidenceTurn && (
        <EvidencePanel
          sources={evidenceTurn.sources}
          activeSourceKey={evidenceSourceKey}
          onClose={() => setEvidenceForId(null)}
        />
      )}
      {lightboxSrc && (
        <Lightbox src={lightboxSrc} onClose={() => setLightboxSrc(null)} />
      )}
    </div>
  )
}
