import { requestJson } from '@/lib/api/client'
import type { GraphData } from '@/lib/types'

interface FetchGraphDataOptions {
  refresh?: boolean
  q?: string
}

export function fetchGraphData({ refresh = false, q = "" }: FetchGraphDataOptions = {}): Promise<GraphData> {
  const params = new URLSearchParams()
  if (q) params.set('q', q)
  if (refresh) params.set('refresh', 'true')
  const path = '/graph/data' + (params.size ? '?' + params : '')
  return requestJson<GraphData>(path, { cache: 'no-store' })
}
