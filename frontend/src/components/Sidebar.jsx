const NAV_ITEMS = [
  { id: 'chat', label: 'Chat', icon: '💬' },
  { id: 'documents', label: 'Documents', icon: '📁' },
]

function relativeDate(iso) {
  const d = new Date(iso)
  const days = Math.floor((Date.now() - d.getTime()) / 86400000)
  if (days <= 0) return "aujourd'hui"
  if (days === 1) return 'hier'
  if (days < 7) return `il y a ${days} j`
  return d.toLocaleDateString('fr-FR', { day: '2-digit', month: 'short' })
}

export default function Sidebar({ view, onNavigate, conversations, activeConversationId, onNewConversation, onSelectConversation }) {
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-mark"><b>HPS</b><span className="slash">/</span></div>
        <div className="brand-sub">Analyste financier IA</div>
      </div>

      <nav className="sidebar-nav">
        {NAV_ITEMS.map((item) => (
          <button
            key={item.id}
            className={`nav-item ${view === item.id ? 'active' : ''}`}
            onClick={() => onNavigate(item.id)}
          >
            <span className="nav-icon" aria-hidden="true">{item.icon}</span>
            {item.label}
          </button>
        ))}
      </nav>

      <button className="new-chat-btn" onClick={onNewConversation}>
        <span aria-hidden="true">＋</span> Nouvelle conversation
      </button>

      <div className="sidebar-label">Conversations</div>
      <div className="conversation-list">
        {conversations.length === 0 && (
          <p className="conversation-empty">Vos conversations apparaîtront ici.</p>
        )}
        {conversations.map((c) => (
          <button
            key={c.id}
            className={`conversation-item ${c.id === activeConversationId ? 'active' : ''}`}
            onClick={() => onSelectConversation(c.id)}
          >
            <span className="conversation-item-title">{c.title}</span>
            <span className="conversation-item-date">{relativeDate(c.updated_at)}</span>
          </button>
        ))}
      </div>

      <div className="sidebar-footer">
        <div className="local-badge">
          <span className="local-dot" aria-hidden="true" />
          <span>100% local — vos données ne quittent jamais cette machine</span>
        </div>
      </div>
    </aside>
  )
}
