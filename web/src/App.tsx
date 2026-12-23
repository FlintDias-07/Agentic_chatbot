import { useEffect, useMemo, useRef, useState } from 'react'
import type { Session } from '@supabase/supabase-js'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  ArrowUp,
  Bot,
  Calculator,
  Check,
  ChevronDown,
  ChevronRight,
  CloudSun,
  Copy,
  FileSearch,
  FileText,
  Loader2,
  LogOut,
  Menu,
  MessageSquare,
  Plus,
  Search,
  ShieldAlert,
  Sparkles,
  Square,
  Trash2,
  TrendingUp,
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

  const uniqueNames = Array.from(new Set(steps.map((s) => s.name)))

  return (
    <div className="mb-3 overflow-hidden rounded-xl border border-zinc-800/90 bg-zinc-900/50 backdrop-blur-sm">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        className="flex w-full items-center justify-between px-3.5 py-2 text-left text-xs font-medium text-zinc-300 transition hover:bg-zinc-800/50"
      >
        <span className="flex flex-wrap items-center gap-2">
          {isStreaming ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
          ) : (
            <Wrench className="h-3.5 w-3.5 text-emerald-400" />
          )}
          <span className="text-zinc-300">
            {isStreaming ? 'Agent running tools' : `Executed ${steps.length} tool step${steps.length > 1 ? 's' : ''}`}
          </span>
          <span className="flex flex-wrap gap-1">
            {uniqueNames.map((name) => (
              <code
                key={name}
                className="rounded-md border border-zinc-700/70 bg-zinc-800/80 px-1.5 py-0.5 text-[10px] text-zinc-200"
              >
                {name}
              </code>
            ))}
          </span>
        </span>
        {open ? (
          <ChevronDown className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
        )}
      </button>

      {open && (
        <div className="space-y-3 border-t border-zinc-800/80 px-3.5 py-3 text-xs">
          {steps.map((step, idx) => (
            <div key={step.id || `${step.name}-${idx}`} className="space-y-1.5">
              <div className="flex items-center gap-2 font-medium text-zinc-200">
                <span className="flex h-4 w-4 items-center justify-center rounded-full bg-zinc-800 text-[10px] text-zinc-400">
                  {idx + 1}
                </span>
                <code className="text-indigo-300">{step.name}</code>
                {!step.output && isStreaming && (
                  <span className="text-[10px] text-amber-400/90">running…</span>
                )}
              </div>
              {Object.keys(step.args || {}).length > 0 && (
                <pre className="overflow-x-auto rounded-lg border border-zinc-800/80 bg-zinc-950/90 p-2.5 text-[11px] text-zinc-300">
                  {JSON.stringify(step.args, null, 2)}
                </pre>
              )}
              {step.output && (
                <pre className="max-h-44 overflow-auto whitespace-pre-wrap rounded-lg border border-emerald-500/15 bg-zinc-950/90 p-2.5 text-[11px] leading-relaxed text-emerald-300/90">
                  {step.output}
                </pre>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {
      // Clipboard API unavailable
    }
  }

  return (
    <button
      type="button"
      onClick={handleCopy}
      title="Copy response"
      className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] text-zinc-500 transition hover:bg-zinc-800/80 hover:text-zinc-200"
    >
      {copied ? (
        <>
          <Check className="h-3 w-3 text-emerald-400" />
          <span className="text-emerald-400">Copied</span>
        </>
      ) : (
        <>
          <Copy className="h-3 w-3" />
          <span>Copy</span>
        </>
      )}
    </button>
  )
}

export default function App() {
  const [session, setSession] = useState<Session | null>(null)
  const [authReady, setAuthReady] = useState(false)

  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [threads, setThreads] = useState<ThreadItem[]>([])
  const [threadSearch, setThreadSearch] = useState('')
  const [threadId, setThreadId] = useState<string>(() => generateThreadId())
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [isStreaming, setIsStreaming] = useState(false)
  const [wakingServer, setWakingServer] = useState(false)
  const [pendingInterrupt, setPendingInterrupt] =
    useState<PendingInterrupt | null>(null)
  const [uploading, setUploading] = useState(false)
  const [indexedFiles, setIndexedFiles] = useState<string[]>([])
  const [errorBanner, setErrorBanner] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const textareaRef = useRef<HTMLTextAreaElement | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)
  const wakeTimerRef = useRef<number | null>(null)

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

  // Auto-resize composer textarea
  useEffect(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`
  }, [input])

  // Auto-scroll to bottom on new messages/tokens
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, pendingInterrupt, isStreaming])

  const filteredThreads = useMemo(() => {
    const q = threadSearch.trim().toLowerCase()
    if (!q) return threads
    return threads.filter((t) => t.title.toLowerCase().includes(q))
  }, [threads, threadSearch])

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
      // Backend might still be waking up
    }
  }

  useEffect(() => {
    if (session) {
      fetchThreads()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session?.user.id])

  const clearWakeTimer = () => {
    if (wakeTimerRef.current !== null) {
      window.clearTimeout(wakeTimerRef.current)
      wakeTimerRef.current = null
    }
    setWakingServer(false)
  }

  const startWakeTimer = () => {
    clearWakeTimer()
    wakeTimerRef.current = window.setTimeout(() => {
      setWakingServer(true)
    }, 3500)
  }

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
    abortControllerRef.current?.abort()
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
    textareaRef.current?.focus()
  }

  const handleStopStreaming = () => {
    abortControllerRef.current?.abort()
    clearWakeTimer()
    setIsStreaming(false)
  }

  const consumeSseStream = async (response: Response) => {
    if (!response.ok || !response.body) {
      throw new Error(`Server returned HTTP ${response.status}`)
    }

    clearWakeTimer()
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
    startWakeTimer()

    const controller = new AbortController()
    abortControllerRef.current = controller

    try {
      const res = await fetch(`${API_URL}/chat/stream`, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ thread_id: threadId, message: trimmed }),
        signal: controller.signal,
      })
      await consumeSseStream(res)
      fetchThreads()
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return
      }
      setErrorBanner(
        err instanceof Error
          ? err.message
          : 'Failed to reach backend API at ' + API_URL
      )
    } finally {
      clearWakeTimer()
      abortControllerRef.current = null
      setIsStreaming(false)
    }
  }

  const handleHitlDecision = async (decision: 'yes' | 'no') => {
    if (isStreaming || !pendingInterrupt) return
    setErrorBanner(null)
    setPendingInterrupt(null)
    setIsStreaming(true)
    startWakeTimer()

    const controller = new AbortController()
    abortControllerRef.current = controller

    try {
      const res = await fetch(`${API_URL}/chat/resume`, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ thread_id: threadId, decision }),
        signal: controller.signal,
      })
      await consumeSseStream(res)
      fetchThreads()
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return
      }
      setErrorBanner(
        err instanceof Error ? err.message : 'Failed to resume HITL workflow.'
      )
    } finally {
      clearWakeTimer()
      abortControllerRef.current = null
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
          content: `Indexed **${data.filename}** (${data.chunks_indexed} chunks stored in your private hybrid BM25 + pgvector workspace). You can now ask questions about it.`,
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

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  if (!authReady) return null
  if (!session) return <AuthScreen />

  const userInitial = (session.user.email || 'U')[0].toUpperCase()

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#0a0a0c] text-zinc-100 antialiased">
      {/* Sidebar */}
      <aside
        className={`${
          sidebarOpen ? 'w-[272px] border-r border-zinc-800/80' : 'w-0'
        } flex shrink-0 flex-col overflow-hidden bg-[#111114] transition-all duration-200`}
      >
        {/* Sidebar Header */}
        <div className="flex h-14 items-center justify-between px-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 shadow-lg shadow-indigo-500/20">
              <Sparkles className="h-3.5 w-3.5 text-white" />
            </div>
            <span className="text-sm font-semibold tracking-tight text-zinc-100">
              Agentic Workspace
            </span>
          </div>
          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-zinc-800/80 hover:text-zinc-100"
            title="Collapse sidebar"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* New Chat + Search */}
        <div className="space-y-2 px-3 pb-3">
          <button
            type="button"
            onClick={handleNewChat}
            className="flex w-full items-center justify-between rounded-xl border border-zinc-800 bg-zinc-900/90 px-3 py-2 text-xs font-medium text-zinc-100 transition hover:border-zinc-700 hover:bg-zinc-800"
          >
            <span className="flex items-center gap-2">
              <Plus className="h-3.5 w-3.5 text-indigo-400" />
              New Chat
            </span>
            <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-500">
              +
            </span>
          </button>

          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-500" />
            <input
              type="text"
              value={threadSearch}
              onChange={(e) => setThreadSearch(e.target.value)}
              placeholder="Search chats..."
              className="w-full rounded-lg border border-zinc-800/80 bg-zinc-950/60 py-1.5 pl-8 pr-2.5 text-xs text-zinc-200 placeholder-zinc-500 transition focus:border-zinc-700 focus:outline-none"
            />
          </div>
        </div>

        {/* Indexed PDFs */}
        {indexedFiles.length > 0 && (
          <div className="border-t border-zinc-800/70 px-3 py-2.5">
            <div className="mb-1.5 px-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
              Knowledge Base
            </div>
            <div className="space-y-1">
              {indexedFiles.map((file) => (
                <div
                  key={file}
                  className="flex items-center gap-2 truncate rounded-lg bg-zinc-900/80 px-2.5 py-1.5 text-xs text-zinc-300"
                >
                  <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
                  <span className="truncate">{file}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Thread History */}
        <div className="flex-1 overflow-y-auto px-3 py-2">
          <div className="mb-1.5 px-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Recent
          </div>
          <div className="space-y-0.5">
            {filteredThreads.length === 0 ? (
              <p className="px-2 py-4 text-center text-[11px] text-zinc-600">
                {threadSearch ? 'No matching chats' : 'No conversations yet'}
              </p>
            ) : (
              filteredThreads.map((thread) => {
                const active = thread.id === threadId
                return (
                  <div
                    key={thread.id}
                    onClick={() => loadThread(thread.id)}
                    className={`group flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-xs transition ${
                      active
                        ? 'bg-zinc-800/90 text-zinc-100'
                        : 'text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200'
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <MessageSquare
                        className={`h-3.5 w-3.5 shrink-0 ${
                          active ? 'text-indigo-400' : 'text-zinc-600'
                        }`}
                      />
                      <span className="truncate">{thread.title}</span>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => handleDeleteThread(e, thread.id)}
                      title="Delete conversation"
                      className="shrink-0 rounded p-1 text-zinc-500 opacity-0 transition hover:bg-red-500/20 hover:text-red-400 group-hover:opacity-100"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                )
              })
            )}
          </div>
        </div>

        {/* User Profile Footer */}
        <div className="border-t border-zinc-800/80 p-3">
          <div className="flex items-center justify-between gap-2 rounded-xl bg-zinc-900/70 px-2.5 py-2">
            <div className="flex min-w-0 items-center gap-2.5">
              <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-indigo-500/20 text-xs font-semibold text-indigo-300 ring-1 ring-indigo-500/30">
                {userInitial}
              </div>
              <span className="truncate text-xs text-zinc-300">
                {session.user.email}
              </span>
            </div>
            <button
              type="button"
              onClick={() => supabase.auth.signOut()}
              title="Sign out"
              className="shrink-0 rounded-lg p-1.5 text-zinc-500 transition hover:bg-zinc-800 hover:text-zinc-100"
            >
              <LogOut className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Minimal Top Header */}
        <header className="flex h-14 items-center justify-between border-b border-zinc-800/60 bg-[#0a0a0c]/85 px-4 backdrop-blur-md">
          <div className="flex items-center gap-2.5">
            {!sidebarOpen && (
              <button
                type="button"
                onClick={() => setSidebarOpen(true)}
                className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100"
                title="Open sidebar"
              >
                <Menu className="h-4.5 w-4.5" />
              </button>
            )}
            <div className="flex items-center gap-2">
              <span className="text-sm font-medium text-zinc-200">
                LangGraph Agent
              </span>
              <span className="hidden rounded-full border border-zinc-800 bg-zinc-900 px-2 py-0.5 text-[10px] font-medium text-zinc-400 sm:inline-block">
                Hybrid RAG • HITL
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {wakingServer && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-[11px] text-amber-300">
                <Loader2 className="h-3 w-3 animate-spin" />
                Waking up server…
              </span>
            )}
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/25 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-400">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              Online
            </span>
          </div>
        </header>

        {/* Scrollable Chat Stream */}
        <main className="flex-1 overflow-y-auto px-4 py-8">
          <div className="mx-auto max-w-3xl space-y-8">
            {messages.length === 0 && !pendingInterrupt && (
              <div className="flex flex-col items-center justify-center py-14 text-center">
                <div className="mb-5 flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-500/20 to-violet-500/20 ring-1 ring-indigo-500/30">
                  <Bot className="h-6 w-6 text-indigo-400" />
                </div>
                <h2 className="text-2xl font-semibold tracking-tight text-zinc-100">
                  What should we work on?
                </h2>
                <p className="mt-2 max-w-md text-sm text-zinc-400">
                  Ask anything, attach a PDF for private hybrid search, or trigger
                  real-time tools with built-in approval guardrails.
                </p>

                <div className="mt-8 grid w-full max-w-2xl grid-cols-1 gap-2.5 text-left sm:grid-cols-2">
                  {[
                    {
                      icon: TrendingUp,
                      title: 'Approval workflow',
                      prompt: 'Purchase 10 shares of Apple',
                      color: 'text-emerald-400',
                    },
                    {
                      icon: FileSearch,
                      title: 'Search my PDFs',
                      prompt: 'Summarize the key skills from my uploaded PDF',
                      color: 'text-indigo-400',
                    },
                    {
                      icon: CloudSun,
                      title: 'Live weather & web',
                      prompt: 'What is the current weather in Mumbai?',
                      color: 'text-amber-400',
                    },
                    {
                      icon: Calculator,
                      title: 'Precision math',
                      prompt: 'Calculate sqrt(144) * 25 + 18^2',
                      color: 'text-violet-400',
                    },
                  ].map(({ icon: Icon, title, prompt, color }) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => sendMessage(prompt)}
                      className="group flex items-start gap-3 rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-3.5 text-left transition hover:border-zinc-700 hover:bg-zinc-900"
                    >
                      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${color}`} />
                      <div className="min-w-0">
                        <div className="text-xs font-medium text-zinc-200 group-hover:text-white">
                          {title}
                        </div>
                        <div className="mt-0.5 truncate text-[11px] text-zinc-500">
                          {prompt}
                        </div>
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((msg, idx) => {
              const isUser = msg.role === 'user'
              const isLast = idx === messages.length - 1
              const citations = !isUser ? extractRagCitations(msg.tool_steps) : []

              if (isUser) {
                return (
                  <div key={idx} className="flex justify-end">
                    <div className="max-w-[78%] rounded-2xl bg-zinc-800/90 px-4 py-2.5 text-sm leading-relaxed text-zinc-100 whitespace-pre-wrap">
                      {msg.content}
                    </div>
                  </div>
                )
              }

              return (
                <div key={idx} className="flex items-start gap-3.5">
                  <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900">
                    <Sparkles className="h-3.5 w-3.5 text-indigo-400" />
                  </div>

                  <div className="min-w-0 flex-1">
                    <ToolAccordion
                      steps={msg.tool_steps}
                      isStreaming={isStreaming && isLast}
                    />

                    <div className="prose prose-invert prose-sm max-w-none break-words leading-7 prose-headings:font-semibold prose-headings:text-zinc-100 prose-p:text-zinc-200 prose-li:text-zinc-200 prose-strong:text-zinc-100 prose-code:rounded prose-code:bg-zinc-800/80 prose-code:px-1 prose-code:py-0.5 prose-code:text-zinc-200 prose-code:before:content-none prose-code:after:content-none prose-pre:rounded-xl prose-pre:border prose-pre:border-zinc-800 prose-pre:bg-zinc-950 prose-pre:p-3.5 prose-hr:border-zinc-800">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {msg.content}
                      </ReactMarkdown>
                      {isStreaming && isLast && (
                        <span className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-indigo-400 align-middle" />
                      )}
                    </div>

                    {citations.length > 0 && (
                      <div className="mt-3 flex flex-wrap gap-1.5">
                        {citations.map((c) => (
                          <span
                            key={`${c.source}-${c.page}`}
                            className="inline-flex items-center gap-1 rounded-full border border-indigo-500/25 bg-indigo-500/10 px-2.5 py-0.5 text-[11px] text-indigo-300"
                          >
                            <FileText className="h-3 w-3" />
                            <span>{c.source}</span>
                            <span className="text-indigo-400/70">p.{c.page}</span>
                          </span>
                        ))}
                      </div>
                    )}

                    {(!isStreaming || !isLast) && msg.content.trim() && (
                      <div className="mt-2 flex flex-wrap items-center gap-2">
                        <CopyButton text={msg.content} />
                        {msg.provider && (
                          <span className="inline-flex items-center gap-1 text-[11px] text-zinc-500">
                            <Zap className="h-3 w-3 text-amber-400/80" />
                            {msg.provider}
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              )
            })}

            {pendingInterrupt && (
              <div className="rounded-2xl border border-amber-500/35 bg-amber-500/[0.07] p-4 backdrop-blur-sm">
                <div className="flex items-start gap-3">
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-amber-500/15">
                    <ShieldAlert className="h-4 w-4 text-amber-400" />
                  </div>
                  <div className="flex-1">
                    <h3 className="text-sm font-semibold text-amber-300">
                      Action requires your approval
                    </h3>
                    <p className="mt-1 text-sm text-zinc-200">
                      {pendingInterrupt.question}
                    </p>
                    <div className="mt-4 flex flex-wrap gap-2.5">
                      <button
                        type="button"
                        onClick={() => handleHitlDecision('yes')}
                        disabled={isStreaming}
                        className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-50"
                      >
                        <Check className="h-3.5 w-3.5" />
                        Approve Action
                      </button>
                      <button
                        type="button"
                        onClick={() => handleHitlDecision('no')}
                        disabled={isStreaming}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-red-500/40 bg-red-500/15 px-4 py-2 text-xs font-semibold text-red-300 transition hover:bg-red-500/25 disabled:opacity-50"
                      >
                        <X className="h-3.5 w-3.5" />
                        Reject
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {errorBanner && (
              <div className="rounded-xl border border-red-500/35 bg-red-500/10 px-4 py-2.5 text-xs text-red-300">
                {errorBanner}
              </div>
            )}

            <div ref={bottomRef} />
          </div>
        </main>

        {/* Floating Composer Dock */}
        <footer className="px-4 pb-4 pt-2">
          <div className="mx-auto max-w-3xl">
            <form
              onSubmit={(e) => {
                e.preventDefault()
                sendMessage()
              }}
              className="rounded-2xl border border-zinc-800 bg-zinc-900/90 p-2 shadow-2xl shadow-black/40 transition focus-within:border-zinc-700"
            >
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                disabled={isStreaming || Boolean(pendingInterrupt)}
                placeholder={
                  pendingInterrupt
                    ? 'Approve or reject the pending action above…'
                    : 'Message Agentic Workspace…'
                }
                className="max-h-44 w-full resize-none bg-transparent px-2.5 py-2 text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none disabled:opacity-60"
              />

              <div className="flex items-center justify-between pt-1">
                <div className="flex items-center gap-1">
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
                    title="Attach PDF to private knowledge base"
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-xs text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100 disabled:opacity-50"
                  >
                    {uploading ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Plus className="h-3.5 w-3.5" />
                    )}
                    <span>{uploading ? 'Indexing…' : 'Attach PDF'}</span>
                  </button>
                </div>

                {isStreaming ? (
                  <button
                    type="button"
                    onClick={handleStopStreaming}
                    title="Stop generating"
                    className="flex h-8 w-8 items-center justify-center rounded-xl bg-zinc-100 text-zinc-900 transition hover:bg-white"
                  >
                    <Square className="h-3 w-3 fill-current" />
                  </button>
                ) : (
                  <button
                    type="submit"
                    disabled={!input.trim() || Boolean(pendingInterrupt)}
                    title="Send message (Enter)"
                    className="flex h-8 w-8 items-center justify-center rounded-xl bg-zinc-100 text-zinc-900 transition hover:bg-white disabled:bg-zinc-800 disabled:text-zinc-600"
                  >
                    <ArrowUp className="h-4 w-4" />
                  </button>
                )}
              </div>
            </form>
            <p className="mt-2 text-center text-[11px] text-zinc-600">
              Press <kbd className="rounded bg-zinc-900 px-1 py-0.5 text-zinc-500">Enter</kbd> to send ·{' '}
              <kbd className="rounded bg-zinc-900 px-1 py-0.5 text-zinc-500">Shift + Enter</kbd> for new line
            </p>
          </div>
        </footer>
      </div>
    </div>
  )
}