import { afterEach, describe, expect, it, vi } from 'vitest'

import { GET, POST } from '../route'

const routeContext = (path: string[]) => ({ params: Promise.resolve({ path }) })

describe('API proxy route', () => {
  afterEach(() => {
    vi.unstubAllEnvs()
    vi.unstubAllGlobals()
  })

  it('injects the server-side backend API token while forwarding path and query', async () => {
    vi.stubEnv('BACKEND_URL', 'http://backend.test')
    vi.stubEnv('BACKEND_API_AUTH_TOKEN', 'server-secret')
    const fetchMock = vi.fn(async (_input: string | URL | Request, _init?: RequestInit) =>
      new Response('ok', { status: 200 }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const response = await GET(
      new Request('http://frontend.test/api/health?verbose=1'),
      routeContext(['health']),
    )

    expect(response.status).toBe(200)
    expect(fetchMock).toHaveBeenCalledWith(
      'http://backend.test/health?verbose=1',
      expect.objectContaining({ method: 'GET' }),
    )
    const headers = fetchMock.mock.calls[0][1]?.headers as Headers
    expect(headers.get('authorization')).toBe('Bearer server-secret')
  })

  it('preserves an explicit caller authorization header', async () => {
    vi.stubEnv('BACKEND_URL', 'http://backend.test')
    vi.stubEnv('BACKEND_API_AUTH_TOKEN', 'server-secret')
    const fetchMock = vi.fn(async (_input: string | URL | Request, _init?: RequestInit) =>
      new Response('ok', { status: 200 }),
    )
    vi.stubGlobal('fetch', fetchMock)

    await POST(
      new Request('http://frontend.test/api/memory', {
        method: 'POST',
        headers: {
          authorization: 'Bearer caller-token',
          'content-type': 'application/json',
        },
        body: JSON.stringify({ content: 'x' }),
      }),
      routeContext(['memory']),
    )

    const headers = fetchMock.mock.calls[0][1]?.headers as Headers
    expect(headers.get('authorization')).toBe('Bearer caller-token')
    expect(headers.get('content-type')).toContain('application/json')
  })
})

describe('business responses through the API proxy', () => {
  afterEach(() => {
    vi.unstubAllEnvs()
    vi.unstubAllGlobals()
  })

  it.each([
    ['export/csv', 'text/csv; charset=utf-8', 'extraction_records.csv', 'id\nx\n'],
    ['export/jsonl', 'application/x-ndjson', 'extraction_records.jsonl', '{"id":"x"}\n'],
    ['graph/export', 'application/xml', 'knowledge_graph.graphml', '<graphml/>'],
  ])('preserves %s download content and attachment headers', async (path, type, file, body) => {
    vi.stubEnv('BACKEND_URL', 'http://backend.test')
    const fetchMock = vi.fn(async () => new Response(body, {
      status: 200,
      headers: {
        'content-type': type,
        'content-disposition': `attachment; filename=${file}`,
        'connection': 'close',
      },
    }))
    vi.stubGlobal('fetch', fetchMock)
    const response = await GET(new Request(`http://frontend.test/api/${path}`),
      routeContext(path.split('/')))
    expect(await response.text()).toBe(body)
    expect(response.headers.get('content-type')).toBe(type)
    expect(response.headers.get('content-disposition')).toBe(`attachment; filename=${file}`)
    expect(response.headers.get('connection')).toBeNull()
  })

  it('forwards uploaded image bytes and the original multipart boundary', async () => {
    vi.stubEnv('BACKEND_URL', 'http://backend.test')
    const boundary = 'multipart/form-data; boundary=synthetic-boundary'
    const encoder = new TextEncoder()
    const prefix = encoder.encode(
      '--synthetic-boundary\r\nContent-Disposition: form-data; name="file"; filename="synthetic.png"\r\nContent-Type: image/png\r\n\r\n',
    )
    const bytes = new Uint8Array([
      ...prefix, 137, 80, 78, 71, ...encoder.encode('\r\n--synthetic-boundary--\r\n'),
    ])
    const request = new Request('http://frontend.test/api/image/search?top_k=3', {
      method: 'POST', headers: { 'content-type': boundary }, body: bytes,
    })
    const fetchMock = vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
      expect(url).toBe('http://backend.test/image/search?top_k=3')
      const upstream = new Request(url, { ...init, duplex: 'half' } as RequestInit)
      expect(upstream.headers.get('content-type')).toBe(boundary)
      expect(new Uint8Array(await upstream.arrayBuffer())).toEqual(bytes)
      return new Response('[]', { headers: { 'content-type': 'application/json' } })
    })
    vi.stubGlobal('fetch', fetchMock)
    const response = await POST(request, routeContext(['image', 'search']))
    expect(response.status).toBe(200)
    expect(await response.json()).toEqual([])
  })

  it.each([
    ['materials', '当前检索版本暂未提供可用的 Measurement 图谱。'],
    ['predict', '本地预测模型或依赖未安装'],
  ])('preserves unavailable %s without making an answer', async (tool, detail) => {
    vi.stubEnv('BACKEND_URL', 'http://backend.test')
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ detail }), {
      status: 503, headers: { 'content-type': 'application/json' },
    })))
    const request = new Request(`http://frontend.test/api/tasks/${tool}`, {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ property: 'specific_capacity' }),
    })
    const response = await POST(request, routeContext(['tasks', tool]))
    expect(response.status).toBe(503)
    expect(await response.json()).toEqual({ detail })
  })
})
