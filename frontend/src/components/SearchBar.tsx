import { useState } from 'react'
import type { FormEvent } from 'react'
import type { QueryMode } from '../types'

interface SearchBarProps {
  mode: QueryMode
  onModeChange: (mode: QueryMode) => void
  onSubmit: (query: string) => void
  pending: boolean
}

const MODES: Array<{ value: QueryMode; label: string; hint: string }> = [
  {
    value: 'answer',
    label: 'Answer',
    hint: 'Grounded answer with cited recipes (POST /answer)',
  },
  {
    value: 'search',
    label: 'Search',
    hint: 'Ranked recipe hits, no generated answer (POST /search)',
  },
]

export function SearchBar({ mode, onModeChange, onSubmit, pending }: SearchBarProps) {
  const [query, setQuery] = useState('')

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const trimmed = query.trim()
    if (!trimmed || pending) return
    onSubmit(trimmed)
    setQuery('')
  }

  return (
    <form className="search-bar" onSubmit={submit}>
      <div className="mode-toggle" role="group" aria-label="Query mode">
        {MODES.map((m) => (
          <button
            key={m.value}
            type="button"
            title={m.hint}
            aria-pressed={mode === m.value}
            className={mode === m.value ? 'toggle-btn active' : 'toggle-btn'}
            onClick={() => onModeChange(m.value)}
          >
            {m.label}
          </button>
        ))}
      </div>
      <div className="search-row">
        <input
          type="text"
          value={query}
          maxLength={500}
          autoFocus
          aria-label="Your question"
          placeholder='e.g. "quick vegan chickpea dinner under 30 minutes"'
          onChange={(event) => setQuery(event.target.value)}
        />
        <button
          type="submit"
          className="ask-btn"
          disabled={pending || query.trim().length === 0}
        >
          Ask
        </button>
      </div>
    </form>
  )
}
