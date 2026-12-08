# B0 `scaffold-dx` — Design

Date: 2026-12-06. Status: draft for approval.
Parent: `docs/superpowers/specs/2026-12-06-rag-eval-platform-design.md` (v1 design), `docs/roadmap.md` (B0 entry).
Branch: `features/project-scaffolding`, merged into `develop`.

## 1. Intent

B0 proves the developer loop end to end before any domain code exists: every process starts, reaches the database,
and the browser sees it, both on the host (`task dev`) and in Compose (`task up`). It also fixes the shape of the
repo and of the `task` commands that later branches extend. No domain logic, no tables.

## 2. Goals, non-goals, anti-goals

**Goals**
- Backend `uv` project (Python 3.12): FastAPI app with `GET /api/health` that checks the database; worker entry point that only logs "idle".
- Alembic initialized with no revisions, so `task setup` already migrates and B1 only adds the first revision.
- Frontend: Vite + React + TS + Biome; one page shows the health result, fetched through the `/api` proxy.
- `docker-compose.yml` with `db`, `api`, `worker`, `frontend`.
- Taskfile: `setup`, `dev` (+ `dev:api`, `dev:worker`, `dev:web`), `db:up`, `db:migrate`, `up`, `down`, `logs`, `check`, `fmt`, `test:unit`, `test`, `doctor`.
- `.env.example`, `.githooks/pre-commit`, `.vscode/launch.json`.

**Non-goals (belong to later branches)**
- Tables, SQLAlchemy models, `db:reset|shell|revision`, data tasks (B1).
- Ollama client code (B2). The API does not call Ollama in B0; only `doctor` does.
- Playwright and `test:e2e` (B7). `setup` gains the Playwright step then.
- `test:integration` (B1), `gen:api` (B7), Recharts (B9).

**Anti-goals**
- A "health OK" that proves nothing: health must fail when the API cannot reach the database.
- A `doctor` that stops at the first problem or reports a failure without saying how to fix it.
- Scaffolding for later: no settings framework, no router modules, no empty packages "for B3".

## 3. Constraints

- Host tools present: go-task 3.54, uv 0.9, Node 24 + npm, Docker Compose v5.
- Ports free on the host: 5432, 8000, 5173, 8080.
- **Ollama listens on `127.0.0.1:11434` only.** Containers cannot reach it until the user adds a systemd override
  (`Environment="OLLAMA_HOST=0.0.0.0"`, then `systemctl daemon-reload && systemctl restart ollama`). This is a host
  change requiring sudo; B0 does not automate it, `doctor` detects it and prints the fix.
- `.gitignore` currently ignores all of `.vscode/` and does not ignore `node_modules/`.

## 4. Approaches

**`task dev` process orchestration**
- **A. go-task alone — chosen by the user.** `dev` runs `db:up`, then `task --output=prefixed --parallel dev:api dev:worker dev:web`.
  Lines are prefixed `[dev:api]` etc.; Ctrl-C stops all. No new tool; each process also runs alone.
  Trade-off: one merged stream; one process exiting stops the others (rare: all three survive code errors).
- B. Process manager (`honcho` + `Procfile`) — rejected: second place to define commands, no gain over A.
- C. TUI manager (`mprocs`/`overmind`) — rejected: new host dependency; upgrade path if the merged stream becomes painful.

**Database wiring in B0**
- **A. Engine + DB-checking health + empty Alembic — chosen by the user.** Proves api↔db on host and in Compose; `setup` has its final shape.
- B. Static health, all DB work in B1 — rejected: "health OK" would not prove Compose networking.

## 5. Decided design

### 5.1 Layout

```
backend/
  pyproject.toml  uv.lock  .python-version (3.12)  alembic.ini  Dockerfile  .dockerignore
  src/rag_eval/
    __init__.py
    db.py          # engine from DATABASE_URL
    api.py         # FastAPI app, GET /api/health
    worker.py      # python -m rag_eval.worker
  migrations/      # alembic init output; env.py reads DATABASE_URL; versions/ empty (.gitkeep)
  tests/unit/test_health.py
frontend/
  (Vite react-ts template, ESLint removed, Biome added)
  vite.config.ts   # proxy /api -> http://localhost:8000
  src/main.tsx  src/App.tsx
  Dockerfile  nginx.conf  .dockerignore
scripts/doctor.sh
docker-compose.yml  Taskfile.yml  .env.example
.githooks/pre-commit
.vscode/launch.json
```

Package name `rag_eval`, src layout (`uv init --package`), so tests import it without path hacks.

### 5.2 Configuration

- Plain environment variables read with `os.environ` (no settings library until there are enough settings to need one).
- `.env.example`:
  - `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` (used by the `db` container and Compose interpolation)
  - `DATABASE_URL=postgresql+psycopg://…@localhost:5432/…` (host dev)
  - `OLLAMA_URL=http://localhost:11434` (host dev)
  - `REQUIRED_MODELS="bge-m3 nomic-embed-text qwen3.5:4b gemma3:4b llama3.2"` (checked by `doctor`; not `OLLAMA_MODELS`, which Ollama itself uses)
- Taskfile loads `.env` with `dotenv: ['.env']` (missing file is ignored).
- Compose: backend services get only `DATABASE_URL` (host `db`, built from the `POSTGRES_*` values) and `OLLAMA_URL` (`http://host.docker.internal:11434`) via `environment:`; no `env_file` until a container needs more of `.env`.

### 5.3 Backend

- Dependencies: `fastapi`, `uvicorn[standard]`, `sqlalchemy`, `psycopg[binary]`, `alembic`. Dev: `pytest`, `httpx` (TestClient), `ruff`, `pyright`, `watchfiles`.
- `db.py`: one `create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True, connect_args={"connect_timeout": 2})`.
- `GET /api/health`: runs `SELECT 1`.
  - OK → `200 {"db": "ok"}`
  - failure → `503 {"db": "<exception message>"}`
  - Returns a Pydantic `Health` model (both status codes declared), so the contract is in OpenAPI for `gen:api`.
  Routes carry the `/api` prefix in FastAPI itself, so Vite and nginx proxy paths through unchanged.
- `worker.py`: configures logging, logs `worker started, idle`, then sleeps in a loop (2 s, the future polling interval). Exits cleanly on SIGTERM/SIGINT.
- Alembic: `alembic init migrations`; `env.py` takes the URL from `DATABASE_URL`, `target_metadata = None` (B1 sets it). `alembic upgrade head` with no revisions succeeds.
- Ruff (lint + format) and pyright configured in `pyproject.toml`.
- Unit test: `/api/health` returns 503 with a `db` error when the database is unreachable (`DATABASE_URL` pointed at a closed port). No DB needed. The 200 path is covered by the acceptance check now and by integration tests from B1.

### 5.4 Frontend

- Vite react-ts template, trimmed to one page. ESLint removed; Biome for lint + format.
- TanStack Query (the stack's data layer) fetches `/api/health`; the page shows API and DB status, or the error.
- npm scripts: `dev`, `build`, `check` (`biome check .`), `fmt` (`biome format --write .`), `typecheck` (`tsc -b`, since the template's root tsconfig only holds project references).

### 5.5 Compose

- Fixed project `name: rag-eval`, so host dev (`task db:up` → `docker compose up -d --wait db`) and `task up` share the same `db` container and `pgdata` volume.
- `db`: `pgvector/pgvector:pg17`, port `5432:5432`, `pg_isready` healthcheck, volume `pgdata`.
- `api`: built from `backend/` (uv official image, `uv sync --frozen --no-dev`); command `uvicorn rag_eval.api:app --host 0.0.0.0 --port 8000`. Not published on the host (nginx proxies; avoids clashing with host dev on 8000). `depends_on: migrate (service_completed_successfully)`, `extra_hosts: ["host.docker.internal:host-gateway"]`.
- `migrate`: same image, one-shot `alembic upgrade head`, `depends_on: db (service_healthy)`. Sole owner of migrations in Compose.
- `worker`: same image, `python -m rag_eval.worker`, same env, `extra_hosts`, `depends_on: migrate`. `init: true` so signals reach Python.
- `frontend`: multi-stage, `node:24-alpine` builds, `nginx:alpine` serves `dist/` with SPA fallback and `location /api/ { proxy_pass http://api:8000; }`. Published on `8080:80`.

### 5.6 Taskfile

| Task | Does |
|---|---|
| `setup` | `uv sync` (backend), `npm ci` (frontend), `cp .env.example .env` if missing, `db:up`, then `task db:migrate` as a sub-process (so the freshly copied `.env` is loaded), `git config core.hooksPath .githooks` |
| `db:up` | `docker compose up -d --wait db` |
| `db:migrate` | `alembic upgrade head` (backend) |
| `dev` | `db:up`, `db:migrate`, then `task --output=prefixed --parallel dev:api dev:worker dev:web` |
| `dev:api` | `uvicorn rag_eval.api:app --reload --port 8000` |
| `dev:worker` | `watchfiles "python -m rag_eval.worker" src` |
| `dev:web` | `npm run dev` (frontend) |
| `up` / `down` / `logs` | `docker compose up -d --build --wait` / `docker compose down` / `docker compose logs -f` |
| `lint` | ruff check, ruff format --check, `npm run check` (also the pre-commit hook) |
| `check` | `lint`, pyright, `npm run typecheck` |
| `fmt` | ruff format, `npm run fmt` |
| `test:unit` | `pytest tests/unit` |
| `test` | `test:unit` (B1 adds `test:integration`) |
| `doctor` | `scripts/doctor.sh` |

Backend tasks run with `dir: backend` and `uv run`; frontend tasks with `dir: frontend`.

### 5.7 `doctor`

A bash script that runs every check, prints `✓`/`✗` per line with a one-line fix for each failure, and exits non-zero if any failed. Checks:

1. Host tools: `docker`, `uv`, `node`, `npm`, `task` on PATH.
2. `.env` present.
3. Docker daemon running.
4. `db` reachable: `docker compose exec db pg_isready` (fix: `task db:up`).
5. Ollama from the host: `curl -sf $OLLAMA_URL/api/tags`.
6. Ollama from a container: `docker compose run --rm --no-deps worker python -c "…urlopen(OLLAMA_URL + '/api/tags')"` (tests the real Compose `extra_hosts` and `OLLAMA_URL`; first run builds the backend image). Fix printed: the `OLLAMA_HOST=0.0.0.0` systemd override from §3.
7. Each model in `REQUIRED_MODELS` present in `/api/tags`.

### 5.8 Git hook, VS Code, ignore rules

- `.githooks/pre-commit`: `task lint` (`ruff check` + `ruff format --check` backend, `npm run check` frontend; `check` reuses it). Plain bash, non-zero exit blocks the commit.
- `.vscode/launch.json`: `api` (debugpy, module `uvicorn`, `rag_eval.api:app --port 8000`, no reload), `worker` (module `rag_eval.worker`), compound `api + worker`. `cwd: backend`, `envFile: ${workspaceFolder}/.env`, `python: ${workspaceFolder}/backend/.venv/bin/python`. Used instead of `dev:api`/`dev:worker` when debugging.
- `.gitignore`: `.vscode/` → `.vscode/*` + `!.vscode/launch.json` (keeps the personal `settings.json` out); add `node_modules/`.
- `docs/roadmap.md`: "merged into `main`" → "merged into `develop`".

## 6. Acceptance

- `task setup && task dev` → `http://localhost:5173` shows API ok, DB ok. Stopping the db (`docker compose stop db`) makes the page show the DB error.
- `task up` → `http://localhost:8080` shows the same.
- `task doctor` lists Ollama and all required models as `✓` (the container check passes once the host override is applied).
- `task check` and `task test` green.

## 7. Calls made (correct if wrong)

- Package `rag_eval`, src layout; worker run as `python -m rag_eval.worker`.
- Plain `os.environ`, no pydantic-settings.
- `pgvector/pgvector:pg17` (newest stable at writing; pg16 is cached locally but there is no data to keep yet).
- Compose frontend on port 8080; Compose `api` not published on the host.
- Compose runs migrations in a one-shot `migrate` service that `api` and `worker` wait for.
- Playwright install deferred from `setup` to B7.
- TanStack Query used already for the health call; Recharts not installed until B9.
- `doctor` as a bash script (`scripts/doctor.sh`), not Taskfile commands, so it reports all failures at once.

## 8. Left to the builder

- Ruff rule selection and pyright strictness level.
- Exact Dockerfile layering, nginx config details, health page markup.
- Log format.
