# Viral Utils

Monorepo containing the FastAPI backend (`api/`) and React + Vite frontend (`web/`).

## Getting Started

### Backend (`api/`)

```bash
cd api
cp .env.example .env
uv sync
uv run alembic upgrade head
make dev
```

### Frontend (`web/`)

```bash
cd web
cp .env.example .env
bun install
bun run dev
```
