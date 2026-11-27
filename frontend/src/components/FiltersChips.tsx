import type { Filters } from '../types'

interface Chip {
  label: string
  kind: 'minutes' | 'tag' | 'ingredient'
}

function buildChips(filters: Filters): Chip[] {
  const chips: Chip[] = []
  if (filters.max_minutes != null) {
    chips.push({ label: `≤ ${filters.max_minutes} min`, kind: 'minutes' })
  }
  for (const tag of filters.required_tags) {
    chips.push({ label: `tag: ${tag}`, kind: 'tag' })
  }
  for (const ingredient of filters.must_contain_ingredients) {
    chips.push({ label: `contains: ${ingredient}`, kind: 'ingredient' })
  }
  return chips
}

/** Small pills showing the structured filters the LLM parsed out of the query. */
export function FiltersChips({ filters }: { filters: Filters }) {
  const chips = buildChips(filters)
  if (chips.length === 0) return null
  return (
    <div className="chips" title="Filters parsed from your question">
      {chips.map((chip) => (
        <span key={chip.label} className={`chip chip-${chip.kind}`}>
          {chip.label}
        </span>
      ))}
    </div>
  )
}
