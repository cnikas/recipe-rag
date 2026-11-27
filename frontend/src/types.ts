/** Mirrors the FastAPI response models in src/recipe_rag/api.py. */

export interface Filters {
  max_minutes: number | null
  required_tags: string[]
  must_contain_ingredients: string[]
  semantic_query: string
}

export interface Source {
  id: number
  title: string
  minutes: number
  tags: string[]
  ingredients: string[]
  similarity: number
  /** 1-based position in the retrieved set; matches the [n] citations in the answer. */
  rank: number | null
}

export interface Hit {
  id: number
  title: string
  minutes: number
  tags: string[]
  ingredients: string[]
  distance: number
  similarity: number
  instructions_snippet: string
}

export interface AnswerResponse {
  answer: string
  sources: Source[]
  filters: Filters
  relaxed: boolean
  refused: boolean
  message: string
}

export interface SearchResponse {
  filters: Filters
  results: Hit[]
  relaxed: boolean
  refused: boolean
  message: string
}

/** Full recipe as returned by GET /api/recipes/{id} — instructions included. */
export interface RecipeDetail {
  id: number
  title: string
  minutes: number
  tags: string[]
  ingredients: string[]
  instructions: string
}

// ── UI state ────────────────────────────────────────────────────────────────

export type QueryMode = 'answer' | 'search'

/** One question in the running list, plus its result once it arrives. */
export interface Entry {
  key: number
  mode: QueryMode
  query: string
  loading: boolean
  error: string | null
  answer: AnswerResponse | null
  search: SearchResponse | null
}
