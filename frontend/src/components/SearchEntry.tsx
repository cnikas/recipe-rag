import type { Entry, SearchResponse } from '../types'
import { FiltersChips } from './FiltersChips'
import { Spinner } from './Spinner'

/** One search: question, parsed filters, and the ranked recipe hits. */
export function SearchEntry({
  entry,
  onOpenRecipe,
}: {
  entry: Entry
  onOpenRecipe: (id: number) => void
}) {
  return (
    <article className="entry">
      <h2 className="question">{entry.query}</h2>
      {entry.loading && (
        <Spinner label="Parsing your question and retrieving recipes…" />
      )}
      {entry.error !== null && <div className="error">{entry.error}</div>}
      {entry.search !== null && (
        <SearchBody search={entry.search} onOpenRecipe={onOpenRecipe} />
      )}
    </article>
  )
}

function SearchBody({
  search,
  onOpenRecipe,
}: {
  search: SearchResponse
  onOpenRecipe: (id: number) => void
}) {
  if (search.refused) {
    return <div className="notice">{search.message}</div>
  }

  return (
    <>
      <FiltersChips filters={search.filters} />
      {search.relaxed && (
        <div className="badge badge-relaxed">Filters were relaxed to find matches.</div>
      )}
      {search.results.length === 0 && <div className="notice">No matching recipes found.</div>}
      {search.results.length > 0 && (
        <ol className="hits">
          {search.results.map((hit) => (
            <li key={hit.id} className="hit-card">
              <button type="button" className="card-button" onClick={() => onOpenRecipe(hit.id)}>
                <span className="card-title">
                  {hit.title}
                  <span className="card-mins">{hit.minutes} min</span>
                </span>
                <span className="card-meta">
                  {Math.max(0, Math.round(hit.similarity * 100))}% match
                  {hit.tags.length > 0 && ` · ${hit.tags.slice(0, 6).join(', ')}`}
                </span>
                <span className="card-ingredients">{hit.ingredients.join(', ')}</span>
                {hit.instructions_snippet.length > 0 && (
                  <span className="card-snippet">{hit.instructions_snippet}</span>
                )}
                <span className="card-open">View full recipe →</span>
              </button>
            </li>
          ))}
        </ol>
      )}
    </>
  )
}
