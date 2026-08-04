// Thin wrapper around the Django /api/ask endpoint (proxied by Vite in dev).
// conversationId is null for a brand-new chat; the server creates one and
// returns its id, which the caller then resends on every later turn.
export async function askAgent(question, agent, history = [], conversationId = null) {
  const res = await fetch('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, agent, history, conversation_id: conversationId }),
  })
  const data = await res.json().catch(() => ({ error: 'réponse illisible' }))
  if (!res.ok && !data.error) data.error = `HTTP ${res.status}`
  return data
}

// Past conversations, most recent first — see documents/views.py::conversations_api.
export async function fetchConversations() {
  const res = await fetch('/api/conversations')
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}

// Full turn-by-turn detail of one conversation, ready to drop into ChatPage's `turns` state.
export async function fetchConversationDetail(id) {
  const res = await fetch(`/api/conversations/${id}`)
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}

// Fetches a rendered PDF page as a blob URL, plus the document's total page
// count (from the X-Total-Pages header) so the evidence panel's prev/next
// controls know their bounds without a second round-trip.
export async function fetchPreview(documentId, page) {
  const res = await fetch(`/api/document-preview?document_id=${documentId}&page=${page}`)
  if (!res.ok) {
    const data = await res.json().catch(() => ({}))
    throw new Error(data.error || `HTTP ${res.status}`)
  }
  const totalPages = Number(res.headers.get('X-Total-Pages')) || null
  const blob = await res.blob()
  return { url: URL.createObjectURL(blob), totalPages }
}

// Opens the original PDF in a new tab, native browser viewer, at `page` if given.
export function documentFileUrl(documentId, page) {
  const base = `/api/document-file?document_id=${documentId}`
  return page ? `${base}#page=${page}` : base
}

// Accueil page summary: real KPIs (base) + real market snapshot (bourse),
// kept as separate fields — see documents/views.py::dashboard_api.
export async function fetchDashboard() {
  const res = await fetch('/api/dashboard')
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}

// Real document catalogue + Qdrant vectorization status — see documents/views.py::documents_api.
export async function fetchDocuments() {
  const res = await fetch('/api/documents')
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}

// Registers a new PDF (saved to disk + a pending Document row). Ingestion
// itself stays a manual follow-up (see documents/views.py::documents_upload).
export async function uploadDocument(file, { year, documentType, language }) {
  const form = new FormData()
  form.append('file', file)
  form.append('year', String(year))
  if (documentType) form.append('document_type', documentType)
  if (language) form.append('language', language)
  const res = await fetch('/api/documents/upload', { method: 'POST', body: form })
  const data = await res.json().catch(() => ({ error: 'réponse illisible' }))
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`)
  return data
}
