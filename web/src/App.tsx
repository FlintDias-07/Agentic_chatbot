import { useEffect, useRef, useState } from 'react'
import type { Session } from '@supabase/supabase-js'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  Bot,
  Check,
  ChevronDown,
  ChevronRight,
  FileText,
  Loader2,
  LogOut,
  Menu,
  MessageSquare,
  Plus,
  Send,
  ShieldAlert,
  Trash2,
  User,
  Wrench,
  X,
  Zap,
} from 'lucide-react'
import { supabase } from './supabase'
import { AuthScreen } from './AuthScreen'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

interface ThreadItem {
  id: string
  title: string
}

interface ToolStep {
  id?: string
  name: string
  args: Record<string, unknown>
  output: string
}

interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  provider?: string
  tool_steps: ToolStep[]
}

interface PendingInterrupt {
  question: string
  symbol?: string
  quantity?: number
}

interface SourceCitation {
  source: string
  page: string
}

function generateThreadId(): string {
  return crypto.randomUUID()
}

function parseSseBuffer(buffer: string): {
  events: Array<{ event: string; data: string }>
  remainder: string
} {
  const parts = buffer.split('\n\n')
  const remainder = parts.pop() || ''
  const events: Array<{ event: string; data: string }> = []

  for (const part of parts) {
    const lines = part.split('\n')
    let event = 'message'
    let data = ''
    for (const line of lines) {
      if (line.startsWith('event:')) {
        event = line.slice(6).trim()
      } else if (line.startsWith('data:')) {
        data += line.slice(5).trim()
      }
    }
    if (data) {
      events.push({ event, data })
    }
  }

  return { events, remainder }
}

function extractRagCitations(steps: ToolStep[]): SourceCitation[] {
  const seen = new Set<string>()
  const citations: SourceCitation[] = []

  for (const step of steps) {
    if (step.name !== 'rag_search' || !step.output) continue
    const regex = /\[Chunk \d+ \| Source: ([^,\]]+), Page: ([^\]]+)\]/g
    let match: RegExpExecArray | null
    while ((match = regex.exec(step.output)) !== null) {
      const source = match[1].trim()
      const page = match[2].trim()
      const key = `${source}|${page}`
      if (!seen.has(key)) {
        seen.add(key)
        citations.push({ source, page })
      }
    }
  }
  return citations
}

function ToolAccordion({
  steps,
  isStreaming,
}: {
  steps: ToolStep[]
  isStreaming?: boolean
}) {
  const [open, setOpen] = useState(Boolean(isStreaming))

  useEffect(() => {
    if (isStreaming && steps.length > 0) {
      setOpen(true)
    }
  }, [isStreaming, steps.length])

  if (!steps.length) return null

  const uniqueNames = Array.from(new Set(steps.map((s) => s.name))).join(', ')

  return (
    <div className="mb-3 overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/70">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium text-zinc-300 transition hover:bg-zinc-800/70"
      >
        <span className="flex items-center gap-2">
          {isStreaming ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
          ) : (
            <Wrench className="h-3.5 w-3.5 text-emerald-400" />
          )}
          <span>
            {isStreaming ? 'Thinking' : 'Thought'} • Used{' '}
            <code className="rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-200">
              {uniqueNames}
            </code>
          </span>
        </span>
        {open ? (
          <ChevronDown className="h-3.5 w-3.5 text-zinc-500" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5 text-zinc-500" />
        )}
      </button>

      {open && (
        <div className="space-y-3 border-t border-zinc-800 px-3 py-3 text-xs">
          {steps.map((step, idx) => (
            <div key={step.id || `${step.name}-${idx}`} className="space-y-1.5">
              <div className="font-semibold text-zinc-200">
                Step {idx + 1}: <code>{step.name}</code>
              </div>
              {Object.keys(step.args || {}).length > 0 && (
                <pre className="overflow-x-auto rounded-lg bg-zinc-950 p-2 text-[11px] text-zinc-300">
                  {JSON.stringify(step.args, null, 2)}
                </pre>
              )}
              {step.output && (
                <div className="space-y-1">
                  <div className="text-[11px] font-medium text-zinc-400">
                    Output:
                  </div>
                  <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-lg bg-zinc-950 p-2 text-[11px] text-emerald-300/90">
                    {step.output}
                  </pre>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

export default function App() {
  const [session, setSession] = useState<Session | null>(null)
  const [authReady, setAuthReady] = useState(false)

  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [threads, setThreads] = useState<ThreadItem[]>([])
  const [threadId, setThreadId] = useState<string>(() => generateThreadId())
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [isStreaming, setIsStreaming] = useState(false)
  const [pendingInterrupt, setPendingInterrupt] =
    useState<PendingInterrupt | null>(null)
  const [uploading, setUploading] = useState(false)
  const [indexedFiles, setIndexedFiles] = useState<string[]>([])
  const [errorBanner, setErrorBanner] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    supabase.auth.getSession().then(({ data }) => {
      setSession(data.session)
      setAuthReady(true)
    })
    const { data: listener } = supabase.auth.onAuthStateChange((_event, next) => {
      setSession(next)
      if (!next) {
        setThreads([])
        setMessages([])
        setPendingInterrupt(null)
        setIndexedFiles([])
        setThreadId(generateThreadId())
      }
    })
    return () => listener.subscription.unsubscribe()
  }, [])

  const authHeaders = (extra: Record<string, string> = {}) => ({
    Authorization: `Bearer ${session?.access_token || ''}`,
    ...extra,
  })

  // Auto-scroll to bottom on new messages/tokens
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, pendingInterrupt, isStreaming])

  // Load saved threads from FastAPI when authenticated
  const fetchThreads = async () => {
    if (!session) return
    try {
      const res = await fetch(`${API_URL}/threads`, {
        headers: authHeaders(),
      })
      if (!res.ok) return
      const data = await res.json()
      setThreads(data.threads || [])
    } catch {
      // Backend might still be starting up
    }
  }

  useEffect(() => {
    if (session) {
      fetchThreads()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session?.user.id])

  const loadThread = async (tid: string) => {
    setErrorBanner(null)
    setThreadId(tid)
    try {
      const res = await fetch(`${API_URL}/threads/${tid}`, {
        headers: authHeaders(),
      })
      if (!res.ok) return
      const data = await res.json()
      setMessages(data.messages || [])
      setPendingInterrupt(data.pending_interrupt || null)
    } catch {
      setErrorBanner('Could not load conversation history from the backend.')
    }
  }

  const handleDeleteThread = async (e: React.MouseEvent, tid: string) => {
    e.stopPropagation()
    try {
      const res = await fetch(`${API_URL}/threads/${tid}`, {
        method: 'DELETE',
        headers: authHeaders(),
      })
      if (!res.ok) return
      setThreads((prev) => prev.filter((t) => t.id !== tid))
      if (tid === threadId) {
        const nextId = generateThreadId()
        setThreadId(nextId)
        setMessages([])
        setPendingInterrupt(null)
      }
    } catch {
      setErrorBanner('Failed to delete conversation.')
    }
  }

  const handleNewChat = () => {
    const newId = generateThreadId()
    setThreadId(newId)
    setMessages([])
    setPendingInterrupt(null)
    setErrorBanner(null)
    setThreads((prev) =>
      prev.some((t) => t.id === newId)
        ? prev
        : [{ id: newId, title: 'New Chat' }, ...prev]
    )
  }

  const consumeSseStream = async (response: Response) => {
    if (!response.ok || !response.body) {
      throw new Error(`Server returned HTTP ${response.status}`)
    }

    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    setMessages((prev) => [
      ...prev,
      { role: 'assistant', content: '', provider: '', tool_steps: [] },
    ])

    const updateLastAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
      setMessages((prev) => {
        if (prev.length === 0) return prev
        const copy = [...prev]
        const lastIdx = copy.length - 1
        if (copy[lastIdx].role !== 'assistant') return prev
        copy[lastIdx] = updater(copy[lastIdx])
        return copy
      })
    }

    while (true) {
      const { value, done } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const { events, remainder } = parseSseBuffer(buffer)
      buffer = remainder

      for (const evt of events) {
        try {
          const payload = JSON.parse(evt.data)

          if (evt.event === 'token') {
            updateLastAssistant((msg) => ({
              ...msg,
              content: msg.content + (payload.text || ''),
            }))
          } else if (evt.event === 'tool_call') {
            updateLastAssistant((msg) => ({
              ...msg,
              tool_steps: [
                ...msg.tool_steps,
                {
                  id: payload.id,
                  name: payload.name || 'tool',
                  args: payload.args || {},
                  output: '',
                },
              ],
            }))
          } else if (evt.event === 'tool_result') {
            updateLastAssistant((msg) => {
              const steps = [...msg.tool_steps]
              const matchIdx = steps.findIndex(
                (s) => s.name === payload.name && !s.output
              )
              if (matchIdx !== -1) {
                steps[matchIdx] = {
                  ...steps[matchIdx],
                  output: payload.output || '',
                }
              } else {
                steps.push({
                  name: payload.name || 'tool',
                  args: {},
                  output: payload.output || '',
                })
              }
              return { ...msg, tool_steps: steps }
            })
          } else if (evt.event === 'interrupt') {
            setPendingInterrupt(payload)
          } else if (evt.event === 'error') {
            setErrorBanner(payload.message || 'An error occurred while streaming.')
          } else if (evt.event === 'done') {
            if (payload.provider) {
              updateLastAssistant((msg) => ({
                ...msg,
                provider: payload.provider,
              }))
            }
          }
        } catch {
          // Ignore malformed chunk
        }
      }
    }

    setMessages((prev) => {
      if (prev.length === 0) return prev
      const last = prev[prev.length - 1]
      if (
        last.role === 'assistant' &&
        !last.content.trim() &&
        last.tool_steps.length === 0
      ) {
        return prev.slice(0, -1)
      }
      return prev
    })
  }

  const sendMessage = async (textToSend?: string) => {
    const trimmed = (textToSend ?? input).trim()
    if (!trimmed || isStreaming || pendingInterrupt) return

    setErrorBanner(null)
    setInput('')
    setThreads((prev) =>
      prev.some((t) => t.id === threadId)
        ? prev
        : [{ id: threadId, title: trimmed.slice(0, 35) }, ...prev]
    )
    setMessages((prev) => [
      ...prev,
      { role: 'user', content: trimmed, tool_steps: [] },
    ])
    setIsStreaming(true)

    try {
      const res = await fetch(`${API_URL}/chat/stream`, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ thread_id: threadId, message: trimmed }),
      })
      await consumeSseStream(res)
      fetchThreads()
    } catch (err) {
      setErrorBanner(
        err instanceof Error
          ? err.message
          : 'Failed to reach backend API at ' + API_URL
      )
    } finally {
      setIsStreaming(false)
    }
  }

  const handleHitlDecision = async (decision: 'yes' | 'no') => {
    if (isStreaming || !pendingInterrupt) return
    setErrorBanner(null)
    setPendingInterrupt(null)
    setIsStreaming(true)

    try {
      const res = await fetch(`${API_URL}/chat/resume`, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ thread_id: threadId, decision }),
      })
      await consumeSseStream(res)
      fetchThreads()
    } catch (err) {
      setErrorBanner(
        err instanceof Error ? err.message : 'Failed to resume HITL workflow.'
      )
    } finally {
      setIsStreaming(false)
    }
  }

  const handlePdfUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return

    setUploading(true)
    setErrorBanner(null)
    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch(`${API_URL}/upload`, {
        method: 'POST',
        headers: authHeaders(),
        body: formData,
      })
      if (!res.ok) {
        throw new Error(`Upload failed (HTTP ${res.status})`)
      }
      const data = await res.json()
      setIndexedFiles((prev) =>
        prev.includes(data.filename) ? prev : [...prev, data.filename]
      )
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Indexed **${data.filename}** (${data.chunks_indexed} chunks stored in your private pgvector space). You can now ask questions about it.`,
          tool_steps: [],
        },
      ])
    } catch (err) {
      setErrorBanner(
        err instanceof Error ? err.message : 'Failed to upload PDF.'
      )
    } finally {
      setUploading(false)
    }
  }

  if (!authReady) return null
  if (!session) return <AuthScreen />

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-zinc-950 text-zinc-100">
      {/* Sidebar */}
      <aside
        className={`${
          sidebarOpen ? 'w-72 border-r border-zinc-800' : 'w-0'
        } flex shrink-0 flex-col overflow-hidden bg-zinc-900/60 transition-all duration-200`}
      >
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
          <div className="flex items-center gap-2 font-semibold text-zinc-100">
            <Bot className="h-5 w-5 text-indigo-400" />
            <span>Agentic Chatbot</span>
          </div>
          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
            title="Collapse sidebar"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-3">
          <button
            type="button"
            onClick={handleNewChat}
            className="flex w-full items-center justify-center gap-2 rounded-xl border border-zinc-700 bg-zinc-800/80 px-3 py-2 text-sm font-medium text-zinc-100 transition hover:bg-zinc-700"
          >
            <Plus className="h-4 w-4" />
            <span>New Chat</span>
          </button>
        </div>

        {indexedFiles.length > 0 && (
          <div className="border-t border-zinc-800 px-3 py-2.5">
            <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              Indexed PDFs
            </div>
            <div className="space-y-1">
              {indexedFiles.map((file) => (
                <div
                  key={file}
                  className="flex items-center gap-2 truncate rounded-lg bg-zinc-800/50 px-2.5 py-1.5 text-xs text-zinc-300"
                >
                  <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
                  <span className="truncate">{file}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="flex-1 overflow-y-auto border-t border-zinc-800 px-3 py-2.5">
          <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Conversations
          </div>
          <div className="space-y-1">
            {threads.map((thread) => {
              const active = thread.id === threadId
              return (
                <div
                  key={thread.id}
                  onClick={() => loadThread(thread.id)}
                  className={`group flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-xs transition ${
                    active
                      ? 'bg-indigo-600/20 text-indigo-300 ring-1 ring-indigo-500/40'
                      : 'text-zinc-400 hover:bg-zinc-800/70 hover:text-zinc-200'
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <MessageSquare className="h-3.5 w-3.5 shrink-0" />
                    <span className="truncate">{thread.title}</span>
                  </div>
                  <button
                    type="button"
                    onClick={(e) => handleDeleteThread(e, thread.id)}
                    title="Delete conversation"
                    className="shrink-0 rounded p-1 text-zinc-500 opacity-0 transition hover:bg-red-500/20 hover:text-red-400 group-hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              )
            })}
          </div>
        </div>

        <div className="border-t border-zinc-800 p-3">
          <button
            type="button"
            onClick={() => supabase.auth.signOut()}
            title="Sign out"
            className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-xs text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100"
          >
            <LogOut className="h-3.5 w-3.5 shrink-0" />
            <span className="truncate">{session.user.email}</span>
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 items-center justify-between border-b border-zinc-800 bg-zinc-950/80 px-4 backdrop-blur">
          <div className="flex items-center gap-3">
            {!sidebarOpen && (
              <button
                type="button"
                onClick={() => setSidebarOpen(true)}
                className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
                title="Open sidebar"
              >
                <Menu className="h-5 w-5" />
              </button>
            )}
            <div>
              <h1 className="text-sm font-semibold text-zinc-100">
                Agentic Chatbot with LangGraph
              </h1>
              <p className="font-mono text-[11px] text-zinc-500">{threadId}</p>
            </div>
          </div>
          <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-400">
            FastAPI • SSE
          </span>
        </header>

        <main className="flex-1 overflow-y-auto px-4 py-6">
          <div className="mx-auto max-w-3xl space-y-6">
            {messages.length === 0 && !pendingInterrupt && (
              <div className="flex flex-col items-center justify-center py-20 text-center">
                <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-indigo-500/10 ring-1 ring-indigo-500/30">
                  <Bot className="h-7 w-7 text-indigo-400" />
                </div>
                <h2 className="text-xl font-semibold text-zinc-100">
                  How can I help you today?
                </h2>
                <p className="mt-2 max-w-md text-sm text-zinc-400">
                  Ask questions about uploaded PDFs, search the web, check
                  weather or stock prices, calculate math, or simulate a stock
                  purchase with Human-in-the-Loop approval.
                </p>
                <div className="mt-6 flex flex-wrap justify-center gap-2">
                  {[
                    'Purchase 10 shares of Apple',
                    'What is the weather in Mumbai?',
                    'Calculate sqrt(144) * 25',
                  ].map((sample) => (
                    <button
                      key={sample}
                      type="button"
                      onClick={() => sendMessage(sample)}
                      className="rounded-full border border-zinc-800 bg-zinc-900 px-3.5 py-1.5 text-xs text-zinc-300 transition hover:border-indigo-500/50 hover:text-white"
                    >
                      {sample}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((msg, idx) => {
              const isUser = msg.role === 'user'
              const isLast = idx === messages.length - 1
              return (
                <div
                  key={idx}
                  className={`flex gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}
                >
                  {!isUser && (
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-indigo-500/15 ring-1 ring-indigo-500/30">
                      <Bot className="h-4 w-4 text-indigo-400" />
                    </div>
                  )}

                  <div
                    className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                      isUser
                        ? 'bg-indigo-600 text-white'
                        : 'border border-zinc-800 bg-zinc-900/70 text-zinc-100'
                    }`}
                  >
                    {!isUser && (
                      <ToolAccordion
                        steps={msg.tool_steps}
                        isStreaming={isStreaming && isLast}
                      />
                    )}
                    <div className="prose prose-invert prose-sm max-w-none break-words prose-pre:rounded-lg prose-pre:bg-zinc-950 prose-pre:p-3 prose-hr:border-zinc-800">
                      {isUser ? (
                        <span className="whitespace-pre-wrap">{msg.content}</span>
                      ) : (
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>
                          {msg.content}
                        </ReactMarkdown>
                      )}
                      {!isUser && isStreaming && isLast && (
                        <span className="ml-1 inline-block h-4 w-1.5 animate-pulse bg-indigo-400 align-middle" />
                      )}
                    </div>
                    {!isUser && (() => {
                      const citations = extractRagCitations(msg.tool_steps)
                      if (!citations.length) return null
                      return (
                        <div className="mt-2.5 flex flex-wrap gap-1.5 border-t border-zinc-800/80 pt-2">
                          {citations.map((c) => (
                            <span
                              key={`${c.source}-${c.page}`}
                              className="inline-flex items-center gap-1 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 text-[11px] text-indigo-300"
                            >
                              <FileText className="h-3 w-3" />
                              <span>{c.source}</span>
                              <span className="text-indigo-400/70">• p.{c.page}</span>
                            </span>
                          ))}
                        </div>
                      )
                    })()}
                    {!isUser && msg.provider && (
                      <div className="mt-2 flex items-center gap-1 text-[11px] text-zinc-500">
                        <Zap className="h-3 w-3 text-amber-400" />
                        <span>{msg.provider}</span>
                      </div>
                    )}
                  </div>

                  {isUser && (
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-zinc-800">
                      <User className="h-4 w-4 text-zinc-300" />
                    </div>
                  )}
                </div>
              )
            })}

            {pendingInterrupt && (
              <div className="rounded-2xl border border-amber-500/40 bg-amber-500/10 p-4">
                <div className="flex items-start gap-3">
                  <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
                  <div className="flex-1">
                    <h3 className="text-sm font-semibold text-amber-300">
                      Human approval required
                    </h3>
                    <p className="mt-1 text-sm text-zinc-200">
                      {pendingInterrupt.question}
                    </p>
                    <div className="mt-4 flex gap-3">
                      <button
                        type="button"
                        onClick={() => handleHitlDecision('yes')}
                        disabled={isStreaming}
                        className="flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-50"
                      >
                        <Check className="h-4 w-4" />
                        Approve Purchase
                      </button>
                      <button
                        type="button"
                        onClick={() => handleHitlDecision('no')}
                        disabled={isStreaming}
                        className="flex items-center gap-1.5 rounded-xl border border-red-500/40 bg-red-500/15 px-4 py-2 text-xs font-semibold text-red-300 transition hover:bg-red-500/25 disabled:opacity-50"
                      >
                        <X className="h-4 w-4" />
                        Reject Purchase
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {errorBanner && (
              <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-2.5 text-xs text-red-300">
                {errorBanner}
              </div>
            )}

            <div ref={bottomRef} />
          </div>
        </main>

        <footer className="border-t border-zinc-800 bg-zinc-950 p-4">
          <form
            onSubmit={(e) => {
              e.preventDefault()
              sendMessage()
            }}
            className="mx-auto flex max-w-3xl items-center gap-2 rounded-2xl border border-zinc-800 bg-zinc-900 px-3 py-2 focus-within:border-indigo-500/60"
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="application/pdf"
              onChange={handlePdfUpload}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={uploading || isStreaming}
              title="Attach PDF for RAG"
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100 disabled:opacity-50"
            >
              {uploading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Plus className="h-5 w-5" />
              )}
            </button>

            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={isStreaming || Boolean(pendingInterrupt)}
              placeholder={
                pendingInterrupt
                  ? 'Approve or reject the pending action above...'
                  : 'Type a message...'
              }
              className="flex-1 bg-transparent text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none disabled:opacity-60"
            />

            <button
              type="submit"
              disabled={!input.trim() || isStreaming || Boolean(pendingInterrupt)}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-white transition hover:bg-indigo-500 disabled:opacity-40"
            >
              {isStreaming ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Send className="h-4 w-4" />
              )}
            </button>
          </form>
        </footer>
      </div>
    </div>
  )
}