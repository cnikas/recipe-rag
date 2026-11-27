# Recipe RAG — web UI

Minimal React (Vite + TypeScript) frontend for the Recipe RAG FastAPI backend.

A search box with two modes — **Answer** (grounded answer with cited recipes via
`POST /answer`) and **Search** (ranked recipe hits via `POST /search`) — and a
running list of your questions showing the parsed filters, the answer, and the
cited source cards.

The Vite dev server proxies `/api/*` to the backend at `http://127.0.0.1:8000`,
so no CORS setup is needed.

## Run

Start the backend first (from the repo root):

```bash
uv run recipe-rag-api
```

Then, from this directory:

```bash
npm install
npm run dev      # http://localhost:5173
```

## Build

```bash
npm run build    # type-checks (tsc) and bundles to dist/
```
