import type { AnswerResponse, RecipeDetail, SearchResponse } from './types'

/** Error thrown when the backend replies with a non-2xx status (or is unreachable). */
export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function requestJson<TRes>(path: string, init: RequestInit): Promise<TRes> {
  let res: Response
  try {
    res = await fetch(path, init)
  } catch {
    throw new ApiError(0, 'Could not reach the server — is the API running?')
  }

  if (!res.ok) {
    let detail = `request failed (${res.status})`
    try {
      const data: unknown = await res.json()
      if (typeof data === 'object' && data !== null && 'detail' in data) {
        const value = (data as { detail: unknown }).detail
        if (typeof value === 'string') detail = value
      }
    } catch {
      // non-JSON error body — keep the generic message
    }
    throw new ApiError(res.status, detail)
  }

  return (await res.json()) as TRes
}

function postJson<TRes>(path: string, body: Record<string, unknown>): Promise<TRes> {
  return requestJson<TRes>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

/** POST /api/answer — grounded LLM answer with cited sources. */
export function fetchAnswer(query: string, topK = 5): Promise<AnswerResponse> {
  return postJson<AnswerResponse>('/api/answer', { query, top_k: topK })
}

/** POST /api/search — ranked hybrid-search hits, no LLM answer. */
export function fetchSearch(query: string, topK = 10): Promise<SearchResponse> {
  return postJson<SearchResponse>('/api/search', { query, top_k: topK })
}

/** GET /api/recipes/{id} — one full recipe, numbered steps included. */
export function fetchRecipe(id: number): Promise<RecipeDetail> {
  return requestJson<RecipeDetail>(`/api/recipes/${id}`, { method: 'GET' })
}
