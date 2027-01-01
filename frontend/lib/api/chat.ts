import type { AgentResponse, QueryPayload } from '@/lib/types'
import { API_BASE } from '@/lib/api/client'

export interface StreamCallbacks {
  onPlan?: (plan: Record<string, unknown>) => void
  onToken?: (text: string) => void
  onDone?: (result: AgentResponse) => void
  onError?: (message: string) => void
}

export function runResearchTaskStream(
  payload: QueryPayload,
  callbacks: StreamCallbacks,
): () => void {
  const controller = new AbortController()
  let finished = false
  const fail = (message: string) => {
    if (finished || controller.signal.aborted) return
    finished = true
    callbacks.onError?.(message)
  }

  fetch(`${API_BASE}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal: controller.signal,
  })
    .then(async (response) => {
      if (!response.ok || !response.body) {
        fail(`HTTP ${response.status}`)
        return
      }

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      const processFrame = (frame: string) => {
        if (finished || controller.signal.aborted || !frame.trim()) return

        const event = frame.match(/^event:\s*(\S+)/m)?.[1] ?? 'message'
        const data = frame.match(/^data:\s*(.+)$/m)?.[1]
        if (!data) return

        let parsed: Record<string, unknown>
        try {
          parsed = JSON.parse(data)
        } catch {
          if (event === 'done' || event === 'error') fail('收到的回答格式不完整，请重试。')
          return
        }
        if (!parsed || typeof parsed !== 'object') return
        if (event === 'plan') {
          callbacks.onPlan?.(parsed)
        } else if (event === 'token') {
          callbacks.onToken?.(String(parsed.text ?? ''))
        } else if (event === 'done') {
          const result = parsed.result as Partial<{ answer: string; summary: string }> | undefined
          if (typeof result?.answer !== 'string' && typeof result?.summary !== 'string') {
            fail('收到的回答格式不完整，请重试。')
            return
          }
          finished = true
          callbacks.onDone?.(parsed as unknown as AgentResponse)
        } else if (event === 'error') {
          fail(String(parsed.message || '回答生成失败，请重试。'))
        }
      }

      const processBufferedFrames = (treatRemainderAsFrame = false) => {
        const frames = buffer.split(/\r?\n\r?\n/)
        buffer = frames.pop() ?? ''

        for (const frame of frames) {
          processFrame(frame)
        }

        if (treatRemainderAsFrame && buffer.trim()) {
          processFrame(buffer)
          buffer = ''
        }
      }

      while (true) {
        const { done, value } = await reader.read()
        if (done) {
          buffer += decoder.decode()
          processBufferedFrames(true)
          fail('连接已结束，未收到完整回答，请重试。')
          break
        }

        buffer += decoder.decode(value, { stream: true })
        processBufferedFrames()
      }
    })
    .catch((error: Error) => {
      if (error.name !== 'AbortError') {
        fail(error.message)
      }
    })

  return () => controller.abort()
}
