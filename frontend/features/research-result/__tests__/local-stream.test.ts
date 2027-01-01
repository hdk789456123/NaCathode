// @vitest-environment node
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, expect, it, vi } from 'vitest'

import { mapAgentResponseToContextSections } from '@/features/research-result/mappers'
import { runResearchTaskStream } from '@/lib/api/chat'
import type { AgentResponse } from '@/lib/types'

afterEach(() => vi.unstubAllGlobals())

const dir = process.env.SIB_LOCAL_SMOKE_DIR

it('maps the completed chat stream with paper and chunk provenance', async () => {
  // A captured response from the local Next.js proxy can replace the synthetic stream.
  const fixture: AgentResponse = {
    task_type: 'fact_qa',
    plan: { sub_tasks: ['检索'], retrieval_focus: ['text'], expected_output_format: 'text', entities: [] },
    citations: [{ source_name: 'Sample', paper_id: 'P1', chunk_id: 'c1', page: 2 }],
    result: { answer: '本地证据' },
    traces: [{ name: 'retrieve', status: 'completed', detail: 'ok' }],
  }
  const expected: AgentResponse = dir
    ? JSON.parse(readFileSync(join(dir, 'chat.json'), 'utf8'))
    : fixture
  const frames = dir
    ? readFileSync(join(dir, 'stream.txt'), 'utf8')
    : 'event: plan\ndata: {}\n\nevent: done\ndata: ' + JSON.stringify(fixture) + '\n\n'
  const bytes = new TextEncoder().encode(frames)
  const response = new Response(new ReadableStream({
    start(controller) {
      for (let start = 0; start < bytes.length; start += 73) {
        controller.enqueue(bytes.slice(start, start + 73))
      }
      controller.close()
    },
  }))
  vi.stubGlobal('fetch', vi.fn(async () => response))
  const onPlan = vi.fn()
  const result = await new Promise<AgentResponse>((resolve, reject) => {
    runResearchTaskStream({ query: 'Na3V2(PO4)3 rate capability' }, {
      onPlan, onDone: resolve, onError: reject,
    })
  })
  expect(onPlan).toHaveBeenCalledOnce()
  const sections = mapAgentResponseToContextSections(result)
  expect(sections.citations.items.length).toBeGreaterThan(0)
  expect(sections.citations.items).toEqual(mapAgentResponseToContextSections(expected).citations.items)
  for (const item of sections.citations.items) {
    expect(item.locationLabel).toContain('paper: ')
    expect(item.locationLabel).toContain('chunk: ')
  }
  expect(sections.traces.items.some(item => item.name === 'retrieve' && item.status === 'completed')).toBe(true)
})
