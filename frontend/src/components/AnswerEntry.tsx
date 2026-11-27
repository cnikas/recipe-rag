import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { AnswerResponse, Entry } from '../types'
import { FiltersChips } from './FiltersChips'
import { Spinner } from './Spinner'

/** One answered question: question, parsed filters, markdown answer, cited sources. */
export function AnswerEntry({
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
        <Spinner label="Parsing your question, retrieving recipes, and writing an answer…" />
      )}
      {entry.error !== null && <div className="error">{entry.error}</div>}
      {entry.answer !== null && (
        <AnswerBody answer={entry.answer} onOpenRecipe={onOpenRecipe} />
      )}
    </article>
  )
}

function AnswerBody({
  answer,
  onOpenRecipe,
}: {
  answer: AnswerResponse
  onOpenRecipe: (id: number) => void
}) {
  if (answer.refused) {
    return <div className="notice">{answer.message || answer.answer}</div>
  }

  return (
    <>
      <FiltersChips filters={answer.filters} />
      {answer.relaxed && (
        <div className="badge badge-relaxed">Filters were relaxed to find matches.</div>
      )}
      <div className="answer">
        <Markdown remarkPlugins={[remarkGfm]}>{answer.answer}</Markdown>
      </div>
      {answer.sources.length > 0 && (
        <section className="sources">
          <h3>Cited recipes</h3>
          {answer.sources.map((source, index) => (
            <div key={source.id} className="source-card">
              <span className="source-rank">{source.rank ?? index + 1}</span>
              <button
                type="button"
                className="card-button source-body"
                onClick={() => onOpenRecipe(source.id)}
              >
                <span className="card-title">
                  {source.title}
                  <span className="card-mins">{source.minutes} min</span>
                </span>
                <span className="card-meta">
                  {Math.max(0, Math.round(source.similarity * 100))}% match
                  {source.tags.length > 0 && ` · ${source.tags.slice(0, 6).join(', ')}`}
                </span>
                <span className="card-ingredients">{source.ingredients.join(', ')}</span>
                <span className="card-open">View full recipe →</span>
              </button>
            </div>
          ))}
        </section>
      )}
    </>
  )
}
