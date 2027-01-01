// @vitest-environment node
import { afterEach, expect, it, vi } from 'vitest'

import { runResearchTaskStream } from './chat'

afterEach(() => vi.unstubAllGlobals())

async function replay(frames: string[], cancel = false) {
  const stream = new ReadableStream({
    start(controller) {
      for (const frame of frames) controller.enqueue(new TextEncoder().encode(frame))
      controller.close()
    },
  })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(stream)))
  const handlers = { onToken: vi.fn(), onDone: vi.fn(), onError: vi.fn() }
  const stop = runResearchTaskStream({ query: 'test' }, handlers)
  if (cancel) stop()
  await new Promise(resolve => setImmediate(resolve))
  return handlers
}

const token = 'event: token\ndata: {"text":"片段"}\n\n'
const done = 'event: done\ndata: {"result":{"answer":"完成"}}\n\n'
const error = 'event: error\ndata: {"message":"请求失败"}\n\n'

it.each(['', token, token + 'event: done\ndata: {', 'event: done\ndata: null\n\n'])(
  'reports EOF without a valid terminal event (%#)', async (raw) => {
    const h = await replay([raw])
    expect(h.onDone).not.toHaveBeenCalled()
    expect(h.onError).toHaveBeenCalledOnce()
  },
)

it('decodes CRLF split across network chunks and completes only once', async () => {
  const h = await replay([token.trimEnd() + '\r', '\n\r\n', done.replaceAll('\n', '\r\n'), error])
  expect(h.onToken).toHaveBeenCalledWith('片段')
  expect(h.onDone).toHaveBeenCalledOnce()
  expect(h.onError).not.toHaveBeenCalled()
})

it('keeps the first error and ignores trailing tokens or completion', async () => {
  const h = await replay([error, token, done])
  expect(h.onError).toHaveBeenCalledExactlyOnceWith('请求失败')
  expect(h.onDone).not.toHaveBeenCalled()
  expect(h.onToken).not.toHaveBeenCalled()
})

it('does not report user cancellation as a lost response', async () => {
  const h = await replay([token], true)
  expect(h.onError).not.toHaveBeenCalled()
  expect(h.onToken).not.toHaveBeenCalled()
})
