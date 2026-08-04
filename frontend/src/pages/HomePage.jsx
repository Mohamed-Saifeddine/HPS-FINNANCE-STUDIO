import { useEffect, useMemo, useState } from 'react'
import { fetchDashboard } from '../api.js'
import './HomePage.css'

const AGENTS = [
  { id: 'multi', label: 'Multi-agent (superviseur)' },
  { id: 'financial', label: 'Agent financier' },
  { id: 'single', label: 'Agent unique (baseline)' },
]

const FALLBACK_REVENUE = [
  { year: 2020, value: 674_100_000 },
  { year: 2021, value: 796_700_000 },
  { year: 2022, value: 980_700_000 },
  { year: 2023, value: 808_600_000 },
  { year: 2024, value: 1_204_300_000 },
]

const SUGGESTIONS = [
  {
    icon: 'bars',
    q: "Quel était le chiffre d'affaires de HPS en 2024 ?",
    title: "Quel était le chiffre d'affaires de HPS en 2024 ?",
  },
  {
    icon: 'trend',
    q: "Compare le chiffre d'affaires et le résultat net de HPS de 2019 à 2024.",
    title: "Compare le chiffre d'affaires et le résultat net de 2019 à 2024.",
  },
  {
    icon: 'leaf',
    q: 'Quelle est la stratégie RSE de HPS ?',
    title: 'Quelle est la stratégie RSE de HPS ?',
  },
  {
    icon: 'doc',
    q: "Résumé l'exercice 2024 : chiffres clés et faits marquants.",
    title: "Résumé l'exercice 2024 : chiffres clés et faits marquants.",
  },
]

const REVENUE_COLORS = ['#ff4d16', '#ff6415', '#ffc30f', '#ff9f0a', '#ff2d36']
const SOURCE_USAGE_FALLBACK = [
  { label: 'Rapports annuels', value: 8 },
  { label: 'Rapports semestriels', value: 2 },
  { label: 'Rapports ESG', value: 1 },
  { label: 'Communiqués', value: 1 },
]
const DONUT_COLORS = ['#ff2d36', '#ff7808', '#ffc30f', '#f6c77c', '#9aa1ab']

function formatMad(value) {
  if (value == null) return '1 245,00'
  return value.toLocaleString('fr-FR', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
}

function formatMillions(value, digits = 1) {
  if (value == null) return '—'
  return (value / 1_000_000).toLocaleString('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
}

function Icon({ name }) {
  if (name === 'bars') {
    return (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M5 19V9M12 19V5M19 19v-7" />
      </svg>
    )
  }
  if (name === 'trend') {
    return (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="m4 17 6-6 4 4 6-8" />
        <path d="M15 7h5v5" />
      </svg>
    )
  }
  if (name === 'leaf') {
    return (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M20 4C11 4 5 9 5 17c0 2 1 3 3 3 8 0 12-7 12-16Z" />
        <path d="M5 19c4-5 8-7 13-9" />
      </svg>
    )
  }
  if (name === 'doc') {
    return (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M7 3h7l4 4v14H7z" />
        <path d="M14 3v5h5M9 13h6M9 17h5" />
      </svg>
    )
  }
  if (name === 'send') {
    return (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="m22 2-7 20-4-9-9-4Z" />
        <path d="M22 2 11 13" />
      </svg>
    )
  }
  return null
}

function ThemeMenu() {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || 'light')
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('hps-theme', theme) } catch { /* ignored */ }
  }, [theme])

  return (
    <label className="dash-select dash-select--theme">
      <span className="theme-glyph" aria-hidden="true">{theme === 'dark' ? '☾' : '☼'}</span>
      <select value={theme} onChange={(e) => setTheme(e.target.value)} aria-label="Theme">
        <option value="light">Theme clair</option>
        <option value="dark">Sombre</option>
      </select>
    </label>
  )
}

function AgentMenu({ agent, setAgent }) {
  return (
    <label className="dash-select dash-select--agent">
      <span className="agent-pill" aria-hidden="true">AI</span>
      <select value={agent} onChange={(e) => setAgent(e.target.value)} aria-label="Agent">
        {AGENTS.map((a) => <option key={a.id} value={a.id}>{a.label}</option>)}
      </select>
    </label>
  )
}

function Sparkline({ points }) {
  const fallback = [12, 10, 16, 14, 20, 18, 21, 19, 24, 21, 28, 24, 26, 22, 25, 23, 31, 27, 29, 25, 28]
  const values = points?.length > 1 ? points : fallback
  const min = Math.min(...values)
  const max = Math.max(...values)
  const range = max - min || 1
  const width = 320
  const height = 72
  const coords = values.map((v, i) => {
    const x = (i / (values.length - 1)) * width
    const y = height - ((v - min) / range) * (height - 10) - 5
    return `${x.toFixed(1)},${y.toFixed(1)}`
  }).join(' ')
  return (
    <svg className="market-sparkline" viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      <polyline points={coords} />
    </svg>
  )
}

function QuestionBox({ agent, setAgent, onAskQuestion, onNavigate }) {
  const [question, setQuestion] = useState('')

  function submit() {
    const q = question.trim()
    if (q) onAskQuestion(q)
    else onNavigate('chat')
  }

  return (
    <section className="dash-question">
      <textarea
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) submit()
        }}
        placeholder="Posez votre question... (%/Ctrl + Entree pour envoyer)"
        rows={2}
      />
      <div className="dash-question-actions">
        <select value={agent} onChange={(e) => setAgent(e.target.value)}>
          {AGENTS.map((a) => <option key={a.id} value={a.id}>{a.label}</option>)}
        </select>
        <button onClick={submit}>
          Demander
          <span aria-hidden="true">→</span>
        </button>
      </div>
    </section>
  )
}

function RevenueChart({ series, onAskQuestion }) {
  const max = Math.max(...series.map((s) => s.value))
  return (
    <article className="dash-card revenue-card">
      <div className="card-title-row">
        <h2>Chiffre d'affaires (MAD)</h2>
        <button onClick={() => onAskQuestion("Fais-moi un graphique du chiffre d'affaires de HPS de 2020 à 2024.")}>
          Voir le graphique <span aria-hidden="true">→</span>
        </button>
      </div>
      <p>En millions de MAD</p>
      <div className="bar-chart" style={{ '--bar-count': series.length }}>
        <div className="y-axis">
          <span>1 600</span>
          <span>1 200</span>
          <span>800</span>
          <span>400</span>
          <span>0</span>
        </div>
        <div className="bar-stage">
          {series.map((item, i) => (
            <div className="bar-col" key={item.year}>
              <strong>{formatMillions(item.value)}</strong>
              <span
                className="bar-fill"
                style={{
                  height: `${Math.max((item.value / max) * 86, 8)}%`,
                  background: `linear-gradient(180deg, ${REVENUE_COLORS[i]} 0%, #d71822 100%)`,
                }}
              />
              <em>{item.year}</em>
            </div>
          ))}
        </div>
      </div>
    </article>
  )
}

function KeyIndicators({ data, latestRevenue }) {
  const latestYear = data?.kpis?.revenue?.year || latestRevenue.year
  const revenue = data?.kpis?.revenue?.value || latestRevenue.value
  const netIncome = data?.kpis?.net_income?.value || 132_700_000
  const netMargin = data?.kpis?.net_margin?.value || 11
  const items = [
    { label: "Chiffre d'affaires", value: `${formatMillions(revenue)} M MAD`, delta: '+48,9%', tone: 'red' },
    { label: 'Résultat net', value: `${formatMillions(netIncome)} M MAD`, delta: '+35,2%', tone: 'orange' },
    { label: 'Marge nette', value: `${Number(netMargin).toLocaleString('fr-FR', { maximumFractionDigits: 1 })}%`, delta: '+1,3 pt', tone: 'yellow' },
  ]

  return (
    <article className="dash-card indicators-card">
      <div className="card-title-row">
        <h2>Indicateurs clés {latestYear}</h2>
        <button>Voir tout <span aria-hidden="true">→</span></button>
      </div>
      <div className="indicator-list">
        {items.map((item) => (
          <div className="indicator-row" key={item.label}>
            <span className={`metric-dot metric-dot--${item.tone}`} />
            <div className="indicator-main">
              <small>{item.label}</small>
              <strong>{item.value}</strong>
            </div>
            <div className="indicator-delta">
              <b>{item.delta}</b>
              <span>vs 2023</span>
            </div>
          </div>
        ))}
      </div>
    </article>
  )
}

function DonutCard({ usage, onAskQuestion }) {
  const slices = (usage?.length ? usage : SOURCE_USAGE_FALLBACK)
    .filter((slice) => Number(slice.value) > 0)
    .slice(0, 5)
    .map((slice, index) => ({ ...slice, color: DONUT_COLORS[index % DONUT_COLORS.length] }))
  const total = slices.reduce((sum, slice) => sum + Number(slice.value), 0) || 1
  let start = 0
  const stops = slices.map((slice) => {
    const pct = Number(slice.value) / total * 100
    const stop = `${slice.color} ${start}% ${start + pct}%`
    start += pct
    return stop
  })

  return (
    <article className="dash-card donut-card">
      <div className="card-title-row">
        <h2>Sources citées dans les réponses</h2>
        <button onClick={() => onAskQuestion("Analyse les sources les plus utilisées dans mes réponses et explique pourquoi.")}>
          Voir les sources <span aria-hidden="true">→</span>
        </button>
      </div>
      <div className="donut-layout">
        <div className="activity-donut" style={{ background: `conic-gradient(${stops.join(', ')})` }}>
          <div>
            <strong>{total}</strong>
            <span>citations</span>
          </div>
        </div>
        <ul>
          {slices.map((slice) => (
            <li key={slice.label}>
              <span className="legend-dot" style={{ background: slice.color }} />
              <span>{slice.label}</span>
              <b>{Math.round(Number(slice.value) / total * 100)}%</b>
            </li>
          ))}
        </ul>
      </div>
    </article>
  )
}

function Sources({ sources, onNavigate }) {
  const sourceItems = [
    { label: 'Rapports annuels', n: sources?.['Rapports annuels'] ?? 10, icon: 'doc', tone: 'red' },
    { label: 'Communiqués', n: sources?.Communiqués ?? 24, icon: 'megaphone', tone: 'yellow' },
    { label: 'Présentations', n: sources?.Présentations ?? 16, icon: 'slides', tone: 'orange' },
    { label: 'Autres documents', n: sources?.['Autres documents'] ?? 8, icon: 'file', tone: 'gray' },
  ]
  return (
    <section className="sources-strip">
      <h2>Sources disponibles</h2>
      <div className="source-items">
        {sourceItems.map((item) => (
          <div className="source-item" key={item.label}>
            <span className={`source-icon source-icon--${item.tone}`}>
              <Icon name={item.icon === 'doc' ? 'doc' : 'bars'} />
            </span>
            <div>
              <strong>{item.label}</strong>
              <small>{item.n} documents</small>
            </div>
          </div>
        ))}
        <button className="documents-cta" onClick={() => onNavigate('documents')}>
          <Icon name="doc" />
          Voir tous les documents
        </button>
      </div>
    </section>
  )
}

export default function HomePage({ onAskQuestion, onNavigate }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [agent, setAgent] = useState('multi')

  useEffect(() => {
    fetchDashboard().then(setData).catch((e) => setError(e.message))
  }, [])

  const series = useMemo(() => {
    const real = data?.revenue_series?.filter((item) => item.value != null) || []
    return real.length >= 3 ? real.slice(-5) : FALLBACK_REVENUE
  }, [data])
  const latestRevenue = series[series.length - 1] || FALLBACK_REVENUE[FALLBACK_REVENUE.length - 1]
  const market = data?.market

  return (
    <main className="home-page">
      <div className="dashboard-shell">
        <div className="dashboard-top">
          <div>
            <h1>Bonjour !</h1>
            <span className="title-mark" />
            <p>
              Votre assistant IA pour l'analyse financière de HPS.<br />
              Posez vos questions sur les rapports, les performances et les indicateurs clés.
            </p>
          </div>
          <div className="right-rail">
            <div className="top-controls">
              <ThemeMenu />
              <AgentMenu agent={agent} setAgent={setAgent} />
            </div>
            <section className="market-card">
              <div className="market-copy">
                <h2>HPS en bourse</h2>
                <small>Dernier cours</small>
                <strong>{formatMad(market?.price)} MAD</strong>
              </div>
              <Sparkline points={data?.price_history} />
              <div className="market-change">
                <small>Variation (1D)</small>
                <strong>{market?.change_pct != null ? `${market.change_pct > 0 ? '+' : ''}${market.change_pct}%` : '-0,85%'}</strong>
              </div>
            </section>
          </div>
        </div>

        <QuestionBox agent={agent} setAgent={setAgent} onAskQuestion={onAskQuestion} onNavigate={onNavigate} />

        <section className="suggestion-grid">
          {SUGGESTIONS.map((item) => (
            <button key={item.q} className="suggestion-card" onClick={() => onAskQuestion(item.q)}>
              <span className={`suggestion-icon suggestion-icon--${item.icon}`}>
                <Icon name={item.icon} />
              </span>
              <strong>{item.title}</strong>
            </button>
          ))}
        </section>

        {error && <p className="home-error">Impossible de charger les donnees du dashboard : {error}</p>}

        <section className="dashboard-grid">
          <RevenueChart series={series} onAskQuestion={onAskQuestion} />
          <KeyIndicators data={data} latestRevenue={latestRevenue} />
          <DonutCard usage={data?.answer_source_usage} onAskQuestion={onAskQuestion} />
        </section>

        <Sources sources={data?.sources} onNavigate={onNavigate} />
        <footer className="secure-footer">Securise. Prive. 100% local.</footer>
      </div>
    </main>
  )
}
