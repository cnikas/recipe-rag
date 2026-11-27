import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchAnswer, fetchSearch } from './api'
import type { Entry, QueryMode } from './types'
import { AnswerEntry } from './components/AnswerEntry'
import { SearchBar } from './components/SearchBar'
import { RecipeModal } from './components/RecipeModal'
import { SearchEntry } from './components/SearchEntry'

export default function App() {
  const [mode, setMode] = useState<QueryMode>('answer')
  const [pending, setPending] = useState(false)
  const [entries, setEntries] = useState<Entry[]>([])
  const [openRecipeId, setOpenRecipeId] = useState<number | null>(null)
  const nextKey = useRef(0)
  const bottomRef = useRef<HTMLDivElement>(null)

  // Keep the newest entry in view as it appears and as its result arrives.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [entries])

  const handleSubmit = useCallback(
    (query: string) => {
      const key = ++nextKey.current
      setEntries((prev) => [
        { key, mode, query, loading: true, error: null, answer: null, search: null },
      ])
      setPending(true)

      const settle = (patch: Partial<Entry>) =>
        setEntries((prev) =>
          prev.map((entry) => (entry.key === key ? { ...entry, loading: false, ...patch } : entry)),
        )

      const request =
        mode === 'answer'
          ? fetchAnswer(query).then((answer) => settle({ answer }))
          : fetchSearch(query).then((search) => settle({ search }))

      request
        .catch((err: unknown) => {
          settle({ error: err instanceof Error ? err.message : 'Unexpected error.' })
        })
        .finally(() => setPending(false))
    },
    [mode],
  )

  return (
    <div className="app">
      <header className="app-header">
        <h1>Recipe RAG</h1>
        <p className="tagline">
          Ask for a recipe in plain English — answers are grounded in retrieved recipes.
        </p>
      </header>

      <SearchBar mode={mode} onModeChange={setMode} onSubmit={handleSubmit} pending={pending} />

      <main className="entries">
        {entries.length === 0 && <EmptyState />}
        {entries.map((entry) =>
          entry.mode === 'answer' ? (
            <AnswerEntry key={entry.key} entry={entry} onOpenRecipe={setOpenRecipeId} />
          ) : (
            <SearchEntry key={entry.key} entry={entry} onOpenRecipe={setOpenRecipeId} />
          ),
        )}
        <div ref={bottomRef} />
      </main>

      <footer className="app-footer">
        Answers are generated only from the retrieved recipes — check the cited sources
        before cooking.
      </footer>
      {openRecipeId !== null && (
        <RecipeModal key={openRecipeId} recipeId={openRecipeId} onClose={() => setOpenRecipeId(null)} />
      )}
    </div>
  )
}

function EmptyState() {
  return (
    <div className="empty-state">
      <p>Try something like:</p>
      <ul>
        <li>quick vegan chickpea dinner under 30 minutes</li>
        <li>something bright and crispy with feta, vegetarian</li>
        <li>easy chocolate dessert with no oven</li>
      </ul>
    </div>
  )
}
