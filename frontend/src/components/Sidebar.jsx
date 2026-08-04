const NAV_ITEMS = [
  { id: 'home', label: 'Accueil', icon: 'home', enabled: true },
  { id: 'chat', label: 'Chat', icon: 'chat', enabled: true },
  { id: 'documents', label: 'Documents', icon: 'folder', enabled: true },
  { id: 'charts', label: 'Graphiques', icon: 'chart' },
  { id: 'dashboards', label: 'Tableaux de bord', icon: 'board' },
  { id: 'alerts', label: 'Alertes', icon: 'bell' },
]

const FALLBACK_CONVERSATIONS = [
  { id: 'demo-ca', title: 'Analyse CA 2020-2024', preview: 'Fais-moi un graphique du chiffre...', time: '20:22', icon: 'dot' },
  { id: 'demo-growth', title: 'Résultat net & croissance', preview: 'Compare le résultat net de HPS...', time: '19:48', icon: 'trend' },
  { id: 'demo-rse', title: 'Stratégie RSE', preview: 'Quelle est la stratégie RSE de...', time: '18:15', icon: 'trend' },
  { id: 'demo-kpi', title: 'KPIs 2024', preview: "Résumé l'exercice 2024...", time: '17:30', icon: 'trend' },
  { id: 'demo-ratios', title: 'Ratios financiers', preview: 'Analyse les principaux ratios...', time: '16:05', icon: 'trend' },
  { id: 'demo-sector', title: 'Secteur & benchmark', preview: 'Compare HPS avec ses pairs...', time: '15:20', icon: 'trend' },
  { id: 'demo-forecast', title: 'Prévisions & tendances', preview: 'Quelles sont les perspectives...', time: '14:10', icon: 'trend' },
]

function formatTime(iso) {
  if (!iso) return ''
  return new Date(iso).toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' })
}

function Icon({ name }) {
  const paths = {
    home: ['M3 11 12 4l9 7', 'M5 10v10h14V10', 'M9 20v-6h6v6'],
    chat: ['M4 5h16v11H8l-4 4z'],
    folder: ['M3 6h6l2 2h10v10H3z'],
    chart: ['M4 19V5', 'M4 19h17', 'M8 16l3-4 3 2 4-7'],
    board: ['M5 5h14v14H5z', 'M9 9h2v6H9z', 'M14 9h2v3h-2z'],
    bell: ['M6 17h12', 'M8 17v-6a4 4 0 0 1 8 0v6', 'M10 20h4'],
    trend: ['M4 16l5-5 4 3 6-7', 'M15 7h4v4'],
    arrow: ['M5 12h14', 'm13 6 6 6-6 6'],
  }
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      {(paths[name] || paths.home).map((d) => <path key={d} d={d} />)}
    </svg>
  )
}

export default function Sidebar({ view, onNavigate, conversations, activeConversationId, onNewConversation, onSelectConversation }) {
  const visibleConversations = conversations.length
    ? conversations.map((c) => ({
      id: c.id,
      title: c.title,
      preview: c.title,
      time: formatTime(c.updated_at),
      real: true,
    }))
    : FALLBACK_CONVERSATIONS

  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-mark"><b>HPS</b><span className="slash">/</span></div>
        <div className="brand-sub">Analyste financier IA</div>
      </div>

      <nav className="sidebar-nav" aria-label="Navigation principale">
        {NAV_ITEMS.map((item) => (
          <button
            key={item.id}
            className={`nav-item ${view === item.id ? 'active' : ''}`}
            onClick={() => item.enabled ? onNavigate(item.id) : undefined}
            type="button"
          >
            <span className="nav-icon"><Icon name={item.icon} /></span>
            <span>{item.label}</span>
          </button>
        ))}
      </nav>

      <div className="sidebar-label">Conversations recentes</div>
      <div className="conversation-list">
        {visibleConversations.map((c, index) => (
          <button
            key={c.id}
            className={`conversation-item ${c.id === activeConversationId || (!conversations.length && index === 0) ? 'active' : ''}`}
            onClick={() => c.real ? onSelectConversation(c.id) : onNewConversation()}
            type="button"
          >
            <span className="conversation-status">
              {c.icon === 'trend' ? <Icon name="trend" /> : null}
            </span>
            <span className="conversation-copy">
              <span className="conversation-title-line">{c.title}</span>
              <span className="conversation-preview">{c.preview}</span>
            </span>
            <span className="conversation-time">{c.time}</span>
          </button>
        ))}
      </div>

      <button className="show-all-btn" onClick={onNewConversation} type="button">
        Tout afficher
        <Icon name="arrow" />
      </button>

      <div className="sidebar-footer">
        <div className="local-badge">
          <span className="local-dot" aria-hidden="true" />
          <div>
            <strong>100% local</strong>
            <span>Vos donnees ne quittent jamais cette machine</span>
          </div>
        </div>
      </div>
    </aside>
  )
}
