import { useCallback, useEffect, useState } from 'react'
import Sidebar from './components/Sidebar.jsx'
import HomePage from './pages/HomePage.jsx'
import ChatPage from './pages/ChatPage.jsx'
import DocumentsPage from './pages/DocumentsPage.jsx'
import { fetchConversationDetail, fetchConversations } from './api.js'

export default function App() {
  const [view, setView] = useState('home') // 'home' | 'chat' | 'documents'
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || 'light')
  const [conversations, setConversations] = useState([])
  const [activeConversationId, setActiveConversationId] = useState(null)
  // Bumped on every "load this conversation" / "new conversation" action so
  // ChatPage's effect re-fires even if, say, the same conversation is
  // reselected (loadedTurns alone wouldn't change identity in that case).
  const [loadKey, setLoadKey] = useState(0)
  const [loadedTurns, setLoadedTurns] = useState([])
  // A chip clicked on Home needs to land as pre-filled text in Chat's composer
  // — text alone can't signal "do this again" if the same chip is clicked
  // twice in a row, so a counter rides along as the real change signal.
  const [chatPrefill, setChatPrefill] = useState({ text: '', key: 0 })

  function askFromHome(text) {
    setChatPrefill({ text, key: chatPrefill.key + 1 })
    setView('chat')
  }

  const refreshConversations = useCallback(() => {
    fetchConversations().then((d) => setConversations(d.conversations)).catch(() => {})
  }, [])

  useEffect(() => { refreshConversations() }, [refreshConversations])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('hps-theme', theme) } catch { /* ignored */ }
  }, [theme])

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
      {/* Both pages stay mounted at all times — switching to Documents while a
          question is generating used to unmount ChatPage entirely, which threw
          away its in-flight request/state, so the answer came back to a
          component that no longer existed and was silently lost. `display`
          (not a conditional render) just shows/hides; `display: contents` on
          the wrapper keeps ChatPage's own root as the real CSS Grid item, so
          the two-column .app layout is unaffected. */}
      <div style={{ display: view === 'home' ? 'contents' : 'none' }}>
        <HomePage onAskQuestion={askFromHome} onNavigate={setView} theme={theme} setTheme={setTheme} />
      </div>
      <div style={{ display: view === 'chat' ? 'contents' : 'none' }}>
        <ChatPage
          conversationId={activeConversationId}
          loadedTurns={loadedTurns}
          loadKey={loadKey}
          prefill={chatPrefill}
          onConversationStarted={handleConversationStarted}
          onTurnCompleted={refreshConversations}
          theme={theme}
          setTheme={setTheme}
        />
      </div>
      <div style={{ display: view === 'documents' ? 'contents' : 'none' }}>
        <DocumentsPage theme={theme} setTheme={setTheme} />
      </div>
    </div>
  )
}