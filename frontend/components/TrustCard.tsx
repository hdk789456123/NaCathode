'use client'

import { ShieldAlert, ShieldCheck } from 'lucide-react'

import type { TrustReport } from '@/lib/types'
import { describeTrust } from '@/lib/trust'

export function TrustCard({ trust }: { trust: TrustReport }) {
  const { score, label, level } = describeTrust(trust)
  const pct = score === null ? null : Math.round(score * 100)
  const supported = level !== 'low'

  return (
    <section className="rounded-[24px] border border-[var(--workspace-border)] bg-white p-4 shadow-[0_12px_28px_rgba(15,23,42,0.05)]">
      <div className="flex items-center justify-between gap-2">
        <p className="text-sm font-semibold text-[var(--text-primary)]">可信度报告</p>
        <span className="rounded-full bg-[var(--workspace-panel-muted)] px-2.5 py-1 text-sm font-semibold text-[var(--text-secondary)]">{label}{pct === null ? '' : ` · ${pct}%`}</span>
      </div>

      {pct !== null ? (
        <div className="mt-3 h-2 overflow-hidden rounded-full bg-[var(--workspace-panel-muted)]">
          <div className="h-full rounded-full bg-[var(--brand-600)]" style={{ width: `${pct}%` }} />
        </div>
      ) : null}

      <p className="mt-2 text-[11px] text-[var(--text-muted)]">{pct === null ? '尚无可用的证据支持度评分。' : '分数表示与当前证据的匹配程度，不代表答案正确概率。'}</p>

      <div className="mt-3 flex items-start gap-2 text-xs text-[var(--text-secondary)]">
        {supported ? (
          <ShieldCheck className="mt-0.5 h-3.5 w-3.5 text-[var(--brand-600)]" />
        ) : (
          <ShieldAlert className="mt-0.5 h-3.5 w-3.5 text-[#f59e0b]" />
        )}
        <p className="leading-6">{trust.recommendation}</p>
      </div>

      <div className="mt-3 grid grid-cols-2 gap-2 text-center">
        <div className="rounded-2xl border border-[var(--workspace-border)] bg-[var(--workspace-panel-muted)] px-2 py-3">
          <p className="text-base font-semibold text-[var(--text-primary)]">{trust.unique_sources}</p>
          <p className="text-[11px] text-[var(--text-muted)]">证据来源</p>
        </div>
        <div className="rounded-2xl border border-[var(--workspace-border)] bg-[var(--workspace-panel-muted)] px-2 py-3">
          <p className="text-base font-semibold text-[var(--text-primary)]">{trust.judge_mode === 'llm_judge' ? 'LLM Judge' : trust.judge_mode === 'insufficient_evidence' ? '证据不足' : trust.judge_mode === 'unavailable' ? '验证未完成' : '关键词匹配'}</p>
          <p className="text-[11px] text-[var(--text-muted)]">评估模式</p>
        </div>
      </div>
    </section>
  )
}
