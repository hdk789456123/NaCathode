export const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? '/api'

export interface RequestJsonOptions extends RequestInit {
  parseAsText?: boolean
}

export async function requestJson<T>(
  path: string,
  options: RequestJsonOptions = {},
): Promise<T> {
  const { parseAsText, ...fetchOptions } = options
  const response = await fetch(`${API_BASE}${path}`, fetchOptions)

  if (!response.ok) {
    throw new Error(await resolveErrorMessage(response))
  }

  if (parseAsText) {
    return (await response.text()) as T
  }

  return (await response.json()) as T
}

async function resolveErrorMessage(response: Response): Promise<string> {
  const fallback = `HTTP ${response.status}`

  try {
    const body = (await response.json()) as { detail?: string | {msg?: string; loc?: string[]}[]; message?: string }
    if (Array.isArray(body.detail)) {
      return body.detail.map(item => [item.loc?.at(-1), item.msg].filter(Boolean).join(' · ')).join('，') || fallback
    }
    return body.detail ?? body.message ?? fallback
  } catch {
    return fallback
  }
}
