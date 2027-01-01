import type { TrustReport } from '@/lib/types'

export function describeTrust(trust: TrustReport) {
  const unavailable = trust.judge_mode === 'insufficient_evidence' || trust.judge_mode === 'unavailable'
  const rawScore = trust.confidence ?? trust.evidence_overlap
  const score = unavailable || !Number.isFinite(rawScore) ? null : Math.max(0, Math.min(1, rawScore))
  // Older conversations did not store a grade. Avoid upgrading them based on overlap alone.
  const level = unavailable || !trust.answer_supported ? 'low' : trust.confidence_level ?? 'medium'
  const label = level === 'high' ? '高可信' : level === 'medium' ? '中可信' : '低可信'
  return { score, level, label }
}
