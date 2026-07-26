import { useCallback, useEffect, useState } from 'react'
import Sidebar from './components/Sidebar.jsx'
import ChatPage from './pages/ChatPage.jsx'
import DocumentsPage from './pages/DocumentsPage.jsx'
import { fetchConversationDetail, fetchConversations } from './api.js'

export default function App() {
  const [view, setView] = useState('chat') // 'chat' | 'documents'
  const [conversations, setConversations] = useState([])
  const [activeConversationId, setActiveConversationId] = useState(null)
  // Bumped on every "load this conversation" / "new conversation" action so
  // ChatPage's effect re-fires even if, say, the same conversation is
  // reselected (loadedTurns alone wouldn't change identity in that case).
  const [loadKey, setLoadKey] = useState(0)
  const [loadedTurns, setLoadedTurns] = useState([])

  const refreshConversations = useCallback(() => {
    fetchConversations().then((d) => setConversations(d.conversations)).catch(() => {})
  }, [])

  useEffect(() => { refreshConversations() }, [refreshConversations])

  function startNewConversation() {
    setActiveConversationId(null)
    setLoadedTurns([])
    setLoadKey((k) => k + 1)
    setView('chat')
  }

  async function openConversation(id) {
    setView('chat')
    try {
      const data = await fetchConversationDetail(id)
      setActiveConversationId(id)
      setLoadedTurns(data.turns)
      setLoadKey((k) => k + 1)
    } catch {
      // Conversation may have been cleared server-side; drop it from the list silently.
      refreshConversations()
    }
  }

  // Called by ChatPage once the first reply of a brand-new chat comes back
  // with a server-assigned conversation_id, so the sidebar list picks it up.
  function handleConversationStarted(id) {
    setActiveConversationId(id)
    refreshConversations()
  }

  return (
    <div className="app">
      <Sidebar
        view={view}
        onNavigate={setView}
        conversations={conversations}
        activeConversationId={activeConversationId}
        onNewConversation={startNewConversation}
        onSelectConversation={openConversation}
      />
      {view === 'chat'
        ? (
          <ChatPage
            conversationId={activeConversationId}
            loadedTurns={loadedTurns}
            loadKey={loadKey}
            onConversationStarted={handleConversationStarted}
            onTurnCompleted={refreshConversations}
          />
        )
        : <DocumentsPage />}
    </div>
  )
}
