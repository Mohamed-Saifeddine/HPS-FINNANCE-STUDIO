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

function Answer({ turn, evidenceOpen, onToggleEvidence }) {
  if (turn.loading) return <div className="meta"><Timer /></div>
  if (turn.error) return <div className="err">Erreur : {turn.error}</div>
  const sourceCount = uniqueSourceCount(turn.sources)
  return (
    <>
      <div className="markdown">
        <ReactMarkdown remarkPlugins={[remarkGfm]}>{turn.answer}</ReactMarkdown>
      </div>
      <div className="bubble-foot">
        <span className="bubble-time">{formatTime(turn.at)} · {turn.elapsed}s</span>
        {turn.tools?.length > 0 && (
          <span className="tools">
            {turn.tools.map((t, i) => <span key={i} className="tool">{t.name}</span>)}
          </span>
        )}
        {sourceCount > 0 && (
          <button className={`evidence-trigger ${evidenceOpen ? 'active' : ''}`} onClick={onToggleEvidence}>
            <span aria-hidden="true">📎</span> {sourceCount} source{sourceCount > 1 ? 's' : ''}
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
        <button className="submit-btn" onClick={onSubmit} disabled={busy || !question.trim()}>
          Demander
        </button>
      </div>
    </div>
  )
}

// How many previous Q/A turns to send back to the agent as conversation context.
const MAX_HISTORY_TURNS = 6
const MAX_HISTORY_ANSWER_CHARS = 800

function buildHistory(turns) {
  return turns
    .filter((t) => !t.loading && !t.error && t.answer)
    .slice(0, MAX_HISTORY_TURNS)
    .reverse()
    .flatMap((t) => [
      { role: 'user', content: t.question },
      { role: 'assistant', content: t.answer.slice(0, MAX_HISTORY_ANSWER_CHARS) },
    ])
}

// Turns loaded from a past conversation carry a real DB id (a plain number);
// give freshly-typed turns a distinguishable string id so the two schemes
// can never collide if the user keeps chatting inside a reopened conversation.
let nextLocalId = 1

export default function ChatPage({ conversationId, loadedTurns, loadKey, onConversationStarted, onTurnCompleted }) {
  const [question, setQuestion] = useState('')
  const [agent, setAgent] = useState('multi')
  const [turns, setTurns] = useState([])
  const [activeConversationId, setActiveConversationId] = useState(conversationId)
  const [evidenceForId, setEvidenceForId] = useState(null)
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
    setQuestion('')
  }, [loadKey]) // eslint-disable-line react-hooks/exhaustive-deps

  async function submit() {
    const q = question.trim()
    if (!q || busy) return
    const history = buildHistory(turns)
    const turn = { id: `local-${nextLocalId++}`, question: q, agent, loading: true, at: new Date() }
    setTurns((prev) => [turn, ...prev])
    setQuestion('')
    const data = await askAgent(q, agent, history, activeConversationId)
    setTurns((prev) => prev.map((t) => (t.id === turn.id ? { ...t, loading: false, at: new Date(), ...data } : t)))
    // Evidence Panel appears automatically once the answer it belongs to has sources.
    if (data?.sources?.length > 0) setEvidenceForId(turn.id)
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
                        onToggleEvidence={() => setEvidenceForId(evidenceForId === turn.id ? null : turn.id)}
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
        <EvidencePanel sources={evidenceTurn.sources} onClose={() => setEvidenceForId(null)} />
      )}
    </div>
  )
}
