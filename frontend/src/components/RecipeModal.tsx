import { useEffect, useState } from 'react'
import { fetchRecipe } from '../api'
import type { RecipeDetail } from '../types'
import { Spinner } from './Spinner'

/** Full-recipe dialog — loads the recipe on open, closes on Escape or overlay click. */
export function RecipeModal({ recipeId, onClose }: { recipeId: number; onClose: () => void }) {
  const [recipe, setRecipe] = useState<RecipeDetail | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    fetchRecipe(recipeId)
      .then((detail) => {
        if (!cancelled) setRecipe(detail)
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Unexpected error.')
      })
    return () => {
      cancelled = true
    }
  }, [recipeId])

  // Close on Escape.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', onKeyDown)
    return () => document.removeEventListener('keydown', onKeyDown)
  }, [onClose])

  // Keep the page behind the overlay from scrolling.
  useEffect(() => {
    document.body.classList.add('modal-open')
    return () => document.body.classList.remove('modal-open')
  }, [])

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-label="Recipe details"
        onClick={(event) => event.stopPropagation()}
      >
        <button type="button" className="modal-close" aria-label="Close" onClick={onClose} autoFocus>
          ✕
        </button>
        {error !== null && <div className="error">{error}</div>}
        {error === null && recipe === null && <Spinner label="Loading recipe…" />}
        {recipe !== null && <RecipeBody recipe={recipe} />}
      </div>
    </div>
  )
}

function RecipeBody({ recipe }: { recipe: RecipeDetail }) {
  // Ingestion stores steps as pre-numbered lines ("1. Preheat …") — strip the
  // embedded numbers and let the <ol> render them.
  const steps = recipe.instructions
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .map((line) => line.replace(/^\d+[.)]\s+/, ''))

  return (
    <>
      <h2 className="modal-title">{recipe.title}</h2>
      <div className="card-meta">
        {recipe.minutes} min
        {recipe.tags.length > 0 && ` · ${recipe.tags.join(', ')}`}
      </div>
      {recipe.ingredients.length > 0 && (
        <section className="modal-section">
          <h3>Ingredients</h3>
          <ul className="modal-ingredients">
            {recipe.ingredients.map((item, index) => (
              <li key={index}>{item}</li>
            ))}
          </ul>
        </section>
      )}
      {steps.length > 0 && (
        <section className="modal-section">
          <h3>Instructions</h3>
          <ol className="modal-steps">
            {steps.map((step, index) => (
              <li key={index}>{step}</li>
            ))}
          </ol>
        </section>
      )}
    </>
  )
}
