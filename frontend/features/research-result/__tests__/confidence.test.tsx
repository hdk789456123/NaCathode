import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ChatMessageAssistant } from '@/components/chat/chat-message-assistant'
import { TrustCard } from '@/components/TrustCard'
import { mapAgentResponseToContextSections } from '@/features/research-result/mappers'
import type { AgentResponse, TrustReport } from '@/lib/types'

const low: TrustReport = {
  confidence: null, confidence_level: 'low', answer_supported: false, evidence_overlap: 0.9,
  unique_sources: 0, judge_mode: 'insufficient_evidence', recommendation: '具体实验条件待核实。',
}
const response: AgentResponse = {
  task_type: 'fact_qa', result: { answer: '通用解释' }, citations: [], traces: [],
  plan: { sub_tasks: [], retrieval_focus: [], expected_output_format: 'answer', entities: [] },
  trust_report: low,
}

describe('answer confidence', () => {
  it('keeps the answer and grade visible in the conversation', () => {
    render(<ChatMessageAssistant message={{ id: '1', role: 'assistant', content: '', timestamp: 1, response }} />)
    expect(screen.getByText('通用解释')).toBeInTheDocument()
    expect(screen.getByText('低可信')).toBeInTheDocument()
  })

  it('does not turn missing verification into a zero or use incidental keyword overlap', () => {
    render(<TrustCard trust={low} />)
    expect(screen.getByText('低可信')).toBeInTheDocument()
    expect(screen.getByText('具体实验条件待核实。')).toBeInTheDocument()
    expect(screen.queryByText(/%/)).toBeNull()
    expect(mapAgentResponseToContextSections(response).trust?.percentage).toBeNull()
  })

  it.each([['high', '高可信'], ['medium', '中可信']] as const)('shows the server grade %s', (level, label) => {
    render(<TrustCard trust={{ ...low, confidence: 0.9, answer_supported: true,
      confidence_level: level, judge_mode: 'llm_judge', unique_sources: 1 }} />)
    expect(screen.getByText(label + ' · 90%')).toBeInTheDocument()
  })
})
