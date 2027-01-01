'use client'

import { useState } from 'react'
import { ArrowUp, Square, WandSparkles } from 'lucide-react'

import { Button } from '@/components/ui/button'

const MODE_OPTIONS = [
  { value: 'hybrid', label: 'Hybrid · 混合召回', hint: '平衡语义与关键词证据' },
  { value: 'dense', label: 'Dense · 向量检索', hint: '适合语义相近问题' },
  { value: 'bm25', label: 'BM25 · 关键词检索', hint: '适合术语与精确匹配' },
] as const

interface ChatComposerProps {
  loading: boolean
  onSubmit: (query: string, mode: string) => boolean
  onStop: () => void
}

export function ChatComposer({ loading, onSubmit, onStop }: ChatComposerProps) {
  const [query, setQuery] = useState('')
  const [mode, setMode] = useState<string>('hybrid')
  const selected = MODE_OPTIONS.find(option => option.value === mode)

  const submit = () => {
    const trimmed = query.trim()
    if (!trimmed || loading) return

    const accepted = onSubmit(trimmed, mode)
    if (accepted) {
      setQuery('')
    }
  }

  return (
    <section className="flex h-full min-h-0 flex-col px-4 py-3">
      <div className="mx-auto flex min-h-0 w-full max-w-5xl flex-1 flex-col rounded-3xl border border-[var(--workspace-border)] bg-white shadow-[var(--workspace-shadow-md)]">
        <label htmlFor="research-query" className="flex shrink-0 items-center gap-2 px-5 pt-4 text-sm font-semibold text-[var(--brand-600)]">
          <WandSparkles className="h-4 w-4" />
          研究问题
        </label>
        <textarea
          id="research-query"
          className="min-h-0 w-full flex-1 resize-none rounded-lg bg-transparent px-5 py-3 text-sm leading-7 outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-blue-300"
          onChange={(event) => {
            setQuery(event.target.value)
          }}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault()
              submit()
            }
          }}
          placeholder="请输入你的研究问题…"
          rows={1}
          value={query}
        />

        <div className="flex shrink-0 items-center justify-between gap-3 rounded-b-3xl border-t border-[var(--workspace-border)] bg-slate-50 px-4 py-3">
          <div className="min-w-0">
            <label className="flex items-center gap-2 text-xs font-semibold text-slate-600">
              <span className="hidden xl:inline">检索策略</span>
              <select
                aria-label="检索策略"
                className="min-w-0 max-w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-800"
                value={mode}
                onChange={event => setMode(event.target.value)}
              >
                {MODE_OPTIONS.map(option => (
                  <option key={option.value} value={option.value}>{option.label}</option>
                ))}
              </select>
            </label>
            <p className="mt-1 truncate text-xs text-slate-500" title={selected?.hint}>{selected?.hint}</p>
          </div>
          {loading ? (
            <Button
              className="h-11 rounded-2xl border-[var(--workspace-border)] bg-white px-4 text-[var(--text-secondary)]"
              onClick={onStop}
              type="button"
              variant="outline"
            >
              <Square className="h-4 w-4" />
              停止
            </Button>
          ) : (
            <Button
              className="h-11 rounded-2xl bg-[var(--text-primary)] px-5 text-white shadow-[0_14px_28px_rgba(15,23,42,0.14)] hover:bg-slate-800"
              disabled={!query.trim()}
              onClick={submit}
              type="button"
            >
              <ArrowUp className="h-4 w-4" />
              发送
            </Button>
          )}
        </div>
      </div>
      <p className="mt-3 text-center text-xs text-[var(--text-muted)]">Enter 发送 · Shift + Enter 换行 · 可拖动工作区分割线调整高度</p>
    </section>
  )
}
