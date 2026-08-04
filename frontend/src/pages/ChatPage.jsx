import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { askAgent } from '../api.js'
import EvidencePanel from '../components/EvidencePanel.jsx'

const AGENTS = [
  { id: 'multi', label: 'Multi-agent (superviseur)' },
  { id: 'financial', label: 'Agent financier' },
  { id: 'single', label: 'Agent unique (baseline)' },
]

const EXAMPLES = [
  "Quel était le chiffre d'affaires de HPS en 2024 ?",
  'Compare le chiffre d\'affaires et le résultat net de HPS entre 2019 et 2024, avec la croissance et le CAGR.',
  'Quelle est la stratégie RSE de HPS ?',
  "Résume l'exercice 2024 : chiffres clés et faits marquants.",
]

let nextTurnId = 1

function formatTime(date) {
  return date.toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })
}

function Timer() {
  const [s, setS] = useState(0)
  useEffect(() => {
    const id = setInterval(() => setS((v) => v + 1), 1000)
    return () => clearInterval(id)
  }, [])
  return <span className="spin-wrap"><span className="spin" /> réflexion… {s}s</span>
}

function uniqueSourceCount(sources) {
  const seen = new Set()
  for (const s of sources || []) seen.add(`${s.document_id}-${s.page}`)
  return seen.size
}

function sourceKey(source) {
  if (!source) return null
  return `${source.document_id}-${source.page}`
}

function dedupeSources(sources) {
  const seen = new Set()
  return (sources || []).filter((source) => {
    const key = sourceKey(source)
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

const CHART_CHOICE_ANSWER_RE = /(quel(?:le)?\s+(?:type|couleur)|quelle\s+couleur|souhaites-tu|souhaitez-vous)[\s\S]{0,120}(graphique|graphe|courbe|barres?|camembert|diagramme|couleur)/i

function needsChartPicker(turn) {
  return Boolean(turn.chart_choice_needed || CHART_CHOICE_ANSWER_RE.test(turn.answer || ''))
}

// Purely illustrative palette for the type-preview thumbnails — NOT the color
// the user will pick next (that's the separate swatch row below).
const PREVIEW_COLORS = ['#c8102e', '#1f4c73', '#2b7a4b', '#d9822b', '#6b4ba1']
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
      <polyline points={PREVIEW_POINTS} fill="none" stroke="#2b7a4b" strokeWidth="2.5" />
      {PREVIEW_POINTS.split(' ').map((p, i) => {
        const [x, y] = p.split(',')
        return <circle key={i} cx={x} cy={y} r="3.5" fill="#2b7a4b" />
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
      <polygon points={`8,58 ${PREVIEW_POINTS} 104,58`} fill="#6b4ba1" opacity="0.25" />
      <polyline points={PREVIEW_POINTS} fill="none" stroke="#6b4ba1" strokeWidth="2.5" />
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

function ChartPicker({ onChoose, seriesCount = 1, seriesLabels = [] }) {
  const [type, setType] = useState(null)
  const [colors, setColors] = useState([])
  const [activeColorIndex, setActiveColorIndex] = useState(0)
  const needsPerValueColors = type === 'bar' || type === 'bar_horizontal' || type === 'pie'
  const colorCount = needsPerValueColors ? Math.max(1, seriesCount) : 1
  const currentColor = colors[activeColorIndex]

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
    <div className="chart-picker">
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
        {colorCount > 1 ? `Couleurs — une par année (${colorCount})` : 'Couleur'}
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
      <button
        className="chart-picker-confirm"
        disabled={!type || colors.length < colorCount || colors.some((color) => !color)}
        onClick={chooseChart}
      >
        Générer le graphique
      </button>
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

function Lightbox({ src, onClose }) {
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  return (
    <div className="lightbox-backdrop" onClick={onClose}>
      <button className="lightbox-close" onClick={onClose} aria-label="Fermer">×</button>
      <img src={src} className="lightbox-img" alt="Graphique agrandi" onClick={(e) => e.stopPropagation()} />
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
          <span className="source-preview-icon" aria-hidden="true">📄</span>
          <span className="source-preview-copy">
            <span className="source-preview-title">{source.source || `Document ${source.document_id}`}</span>
            <span className="source-preview-meta">
              {source.year ? `${source.year} · ` : ''}page {source.page}
              {source.verified ? ' · vérifiée' : ''}
            </span>
          </span>
          <span className="source-preview-action">Aperçu</span>
        </button>
      ))}
    </div>
  )
}

function Answer({ turn, evidenceOpen, onToggleEvidence, onSourceSelect, onChartChoice, onImageClick }) {
  if (turn.loading) return <div className="meta"><Timer /></div>
  if (turn.error) return <div className="err">Erreur : {turn.error}</div>
  const sourceCount = uniqueSourceCount(turn.sources)
  return (
    <>
      <div className="markdown">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={{ img: (props) => <MarkdownImage {...props} onImageClick={onImageClick} /> }}
        >
          {turn.answer}
        </ReactMarkdown>
      </div>
      {sourceCount > 0 && <SourcePreviewStrip sources={turn.sources} onSelect={onSourceSelect} />}
      {needsChartPicker(turn) && onChartChoice && (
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

function Composer({ question, setQuestion, agent, setAgent, busy, onSubmit, autoFocus }) {
  function onKey(e) {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) onSubmit()
  }
  return (
    <div className="composer-box">
      <textarea
        autoFocus={autoFocus}
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        onKeyDown={onKey}
        placeholder="Posez votre question… (⌘/Ctrl + Entrée pour envoyer)"
        rows={2}
      />
      <div className="composer-controls">
        <select value={agent} onChange={(e) => setAgent(e.target.value)}>
          {AGENTS.map((a) => <option key={a.id} value={a.id}>{a.label}</option>)}
        </select>
        <button className="submit-btn" onClick={() => onSubmit()} disabled={busy || !question.trim()}>
          Demander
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

export default function ChatPage({ conversationId, loadedTurns, loadKey, prefill, onConversationStarted, onTurnCompleted }) {
  const [question, setQuestion] = useState('')
  const [agent, setAgent] = useState('multi')
  const [turns, setTurns] = useState([])
  const [activeConversationId, setActiveConversationId] = useState(conversationId)
  const [evidenceForId, setEvidenceForId] = useState(null)
  const [evidenceSourceKey, setEvidenceSourceKey] = useState(null)
  const [lightboxSrc, setLightboxSrc] = useState(null)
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
    const turn = { id: `local-${nextLocalId++}`, question: q, agent, loading: true, at: new Date() }
    setTurns((prev) => [turn, ...prev])
    setQuestion('')
    const data = await askAgent(q, agent, history, activeConversationId)
    setTurns((prev) => prev.map((t) => (t.id === turn.id ? { ...t, loading: false, at: new Date(), ...data } : t)))
    // Evidence Panel appears automatically once the answer it belongs to has sources.
    if (data?.sources?.length > 0) {
      setEvidenceForId(turn.id)
      setEvidenceSourceKey(sourceKey(dedupeSources(data.sources)[0]))
    }
    if (data?.conversation_id && data.conversation_id !== activeConversationId) {
      setActiveConversationId(data.conversation_id)
      onConversationStarted?.(data.conversation_id)
    } else {
      onTurnCompleted?.()
    }
  }

  const evidenceTurn = turns.find((t) => t.id === evidenceForId)

  return (
    <div className={`chat-page ${started ? 'chat-page--active' : 'chat-page--empty'}`}>
      <div className="chat-main">
        {!started && (
          <div className="chat-hero">
            <h1>Bonjour 👋</h1>
            <p>Posez une question sur les rapports HPS. L'assistant s'appuie sur les documents indexés pour répondre avec des sources vérifiables.</p>
            <Composer
              question={question} setQuestion={setQuestion} agent={agent} setAgent={setAgent}
              busy={busy} onSubmit={submit} autoFocus
            />
            <div className="chips">
              {EXAMPLES.map((ex) => (
                <button key={ex} className="chip" onClick={() => setQuestion(ex)}>{ex}</button>
              ))}
            </div>
            <p className="chat-placeholder">Votre conversation s'affichera ici, avec les sources exactes utilisées pour chaque réponse.</p>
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
                    <div className="msg-bubble msg-bubble-ai">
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
                      />
                    </div>
                  </div>
                </article>
              ))}
            </div>

            <div className="composer composer--docked">
              <Composer question={question} setQuestion={setQuestion} agent={agent} setAgent={setAgent} busy={busy} onSubmit={submit} />
              <div className="chips chips--compact">
                {EXAMPLES.map((ex) => (
                  <button key={ex} className="chip" onClick={() => setQuestion(ex)}>{ex}</button>
                ))}
              </div>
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
