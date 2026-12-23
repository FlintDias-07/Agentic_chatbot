import { useState } from 'react'
import {
  ArrowRight,
  CheckCircle2,
  Eye,
  EyeOff,
  FileText,
  Loader2,
  Lock,
  ShieldCheck,
  Sparkles,
  Wrench,
} from 'lucide-react'
import { supabase } from './supabase'

export function AuthScreen() {
  const [mode, setMode] = useState<'signin' | 'signup'>('signin')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [loading, setLoading] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    setMessage(null)

    try {
      if (mode === 'signin') {
        const { error } = await supabase.auth.signInWithPassword({
          email,
          password,
        })
        if (error) throw error
      } else {
        const { error } = await supabase.auth.signUp({ email, password })
        if (error) throw error
        setMessage(
          'Account created. Check your inbox to confirm your email, then sign in.'
        )
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed.')
    } finally {
      setLoading(false)
    }
  }

  const switchMode = (next: 'signin' | 'signup') => {
    setMode(next)
    setError(null)
    setMessage(null)
  }

  return (
    <div className="grid min-h-screen w-full bg-[#0a0a0c] text-zinc-100 antialiased lg:grid-cols-2">
      {/* Left Showcase Panel (Desktop) */}
      <div className="relative hidden flex-col justify-between overflow-hidden border-r border-zinc-800/80 bg-[#111114] p-10 lg:flex">
        {/* Subtle ambient background glow */}
        <div className="pointer-events-none absolute -left-24 -top-24 h-80 w-80 rounded-full bg-indigo-500/15 blur-3xl" />
        <div className="pointer-events-none absolute -bottom-24 right-0 h-80 w-80 rounded-full bg-violet-600/10 blur-3xl" />

        {/* Brand Header */}
        <div className="relative z-10 flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 shadow-lg shadow-indigo-500/20">
            <Sparkles className="h-4 w-4 text-white" />
          </div>
          <span className="text-sm font-semibold tracking-tight text-zinc-100">
            Agentic Workspace
          </span>
        </div>

        {/* Center Headline + Subtle Product Preview */}
        <div className="relative z-10 my-auto max-w-md space-y-6">
          <div className="space-y-2.5">
            <h2 className="text-3xl font-semibold tracking-tight text-zinc-50">
              Your private AI agent with tools, memory, and citations.
            </h2>
            <p className="text-sm leading-relaxed text-zinc-400">
              Query your own PDFs with hybrid BM25 + pgvector search, inspect
              every tool call in real time, and approve sensitive actions before
              they run.
            </p>
          </div>

          {/* Mini Agentic Preview Card */}
          <div className="space-y-3 rounded-2xl border border-zinc-800/90 bg-[#0a0a0c]/80 p-4 shadow-2xl shadow-black/40 backdrop-blur-sm">
            <div className="flex justify-end">
              <div className="rounded-xl bg-zinc-800/90 px-3 py-1.5 text-xs text-zinc-200">
                Summarize key skills from my uploaded PDF
              </div>
            </div>

            <div className="space-y-2">
              <div className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900/90 px-2.5 py-1 text-[11px] text-zinc-300">
                <Wrench className="h-3 w-3 text-emerald-400" />
                <span>Executed 1 tool step</span>
                <code className="rounded bg-zinc-800 px-1 py-0.5 text-[10px] text-indigo-300">
                  rag_search
                </code>
              </div>

              <p className="text-xs leading-relaxed text-zinc-300">
                Your profile highlights Python, FastAPI, LangGraph, and hybrid
                retrieval pipelines deployed with Docker and Supabase.
              </p>

              <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                <span className="inline-flex items-center gap-1 rounded-full border border-indigo-500/25 bg-indigo-500/10 px-2 py-0.5 text-[10px] text-indigo-300">
                  <FileText className="h-2.5 w-2.5" />
                  resume.pdf • p.1
                </span>
                <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/25 bg-amber-500/10 px-2 py-0.5 text-[10px] text-amber-300">
                  <ShieldCheck className="h-2.5 w-2.5" />
                  HITL Guardrails
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Bottom Trust Row */}
        <div className="relative z-10 flex items-center gap-5 text-[11px] text-zinc-500">
          <span className="flex items-center gap-1.5">
            <Lock className="h-3.5 w-3.5 text-zinc-400" />
            Per-user data isolation
          </span>
          <span className="flex items-center gap-1.5">
            <ShieldCheck className="h-3.5 w-3.5 text-zinc-400" />
            Supabase Auth &amp; Postgres
          </span>
        </div>
      </div>

      {/* Right Auth Form Panel */}
      <div className="flex flex-col justify-between p-6 sm:p-10">
        {/* Mobile Brand Header */}
        <div className="flex items-center gap-2.5 lg:hidden">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600">
            <Sparkles className="h-3.5 w-3.5 text-white" />
          </div>
          <span className="text-sm font-semibold tracking-tight text-zinc-100">
            Agentic Workspace
          </span>
        </div>

        {/* Form Container */}
        <div className="mx-auto my-auto w-full max-w-[360px] py-10">
          <div className="mb-7 space-y-1.5 text-center">
            <h1 className="text-2xl font-semibold tracking-tight text-zinc-50">
              {mode === 'signin' ? 'Welcome back' : 'Create your account'}
            </h1>
            <p className="text-sm text-zinc-400">
              {mode === 'signin'
                ? 'Sign in to continue to your private workspace'
                : 'Get started with your own threads and PDFs'}
            </p>
          </div>

          {/* Segmented Mode Switcher */}
          <div className="mb-6 grid grid-cols-2 rounded-xl border border-zinc-800/80 bg-zinc-900/60 p-1">
            <button
              type="button"
              onClick={() => switchMode('signin')}
              className={`rounded-lg py-1.5 text-xs font-medium transition ${
                mode === 'signin'
                  ? 'bg-zinc-800 text-zinc-100 shadow-sm'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => switchMode('signup')}
              className={`rounded-lg py-1.5 text-xs font-medium transition ${
                mode === 'signup'
                  ? 'bg-zinc-800 text-zinc-100 shadow-sm'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Create Account
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="space-y-1.5">
              <label
                htmlFor="auth-email"
                className="block text-xs font-medium text-zinc-300"
              >
                Email address
              </label>
              <input
                id="auth-email"
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                className="w-full rounded-xl border border-zinc-800 bg-zinc-900/70 px-3.5 py-2.5 text-sm text-zinc-100 placeholder-zinc-500 transition focus:border-zinc-600 focus:bg-zinc-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
              />
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="auth-password"
                className="block text-xs font-medium text-zinc-300"
              >
                Password
              </label>
              <div className="relative">
                <input
                  id="auth-password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete={
                    mode === 'signin' ? 'current-password' : 'new-password'
                  }
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={
                    mode === 'signin'
                      ? 'Enter your password'
                      : 'At least 6 characters'
                  }
                  className="w-full rounded-xl border border-zinc-800 bg-zinc-900/70 py-2.5 pl-3.5 pr-10 text-sm text-zinc-100 placeholder-zinc-500 transition focus:border-zinc-600 focus:bg-zinc-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-md p-1 text-zinc-500 transition hover:text-zinc-200"
                >
                  {showPassword ? (
                    <EyeOff className="h-4 w-4" />
                  ) : (
                    <Eye className="h-4 w-4" />
                  )}
                </button>
              </div>
            </div>

            {error && (
              <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-300">
                {error}
              </div>
            )}

            {message && (
              <div className="flex items-start gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5 text-xs text-emerald-300">
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{message}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-zinc-100 py-2.5 text-sm font-semibold text-zinc-950 transition hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <>
                  <span>{mode === 'signin' ? 'Continue' : 'Create Account'}</span>
                  <ArrowRight className="h-4 w-4" />
                </>
              )}
            </button>
          </form>

          <p className="mt-6 text-center text-xs text-zinc-500">
            {mode === 'signin'
              ? "Don't have an account? "
              : 'Already have an account? '}
            <button
              type="button"
              onClick={() =>
                switchMode(mode === 'signin' ? 'signup' : 'signin')
              }
              className="font-medium text-zinc-200 underline-offset-4 transition hover:text-white hover:underline"
            >
              {mode === 'signin' ? 'Sign up' : 'Sign in'}
            </button>
          </p>
        </div>

        {/* Footer */}
        <p className="text-center text-[11px] text-zinc-600 lg:text-left">
          Protected with Supabase Auth • Isolated threads &amp; vector storage
        </p>
      </div>
    </div>
  )
}
