# B0 `scaffold-dx` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A runnable skeleton: API (DB-checking health), idle worker, one-page frontend and Postgres, started on the host with `task dev` and in Compose with `task up`, plus `doctor`, `check`, `test` and the pre-commit hook.

**Architecture:** One backend `uv` package `rag_eval` (src layout) serves both the FastAPI app and the worker entry point. Postgres runs in Compose in both modes; Compose project name `rag-eval` makes host dev and `task up` share the `db` container and volume. The frontend reaches the API only through `/api` (Vite proxy on the host, nginx in Compose).

**Tech Stack:** Python 3.12, uv, FastAPI, SQLAlchemy 2, psycopg 3, Alembic, pytest, ruff, pyright; Vite + React + TS, TanStack Query, Biome; Docker Compose, `pgvector/pgvector:pg17`, nginx; go-task.

**Spec:** `docs/superpowers/specs/2026-12-06-b0-scaffold-dx-design.md` (read it with this plan; section numbers below refer to it).

## Global Constraints

- Python `3.12`; package `rag_eval`, src layout (`uv init --package`).
- Config is plain `os.environ`; no pydantic-settings or other settings library.
- `GET /api/health`: `200 {"status": "ok", "db": "ok"}` or `503 {"status": "error", "db": "<exception message>"}`. Route prefix `/api` lives in FastAPI.
- Engine: `create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True, connect_args={"connect_timeout": 2})`.
- Worker logs `worker started, idle`, sleeps in 2 s steps, exits cleanly (code 0) on SIGTERM/SIGINT.
- DB image `pgvector/pgvector:pg17`; Compose `name: rag-eval`; volume `pgdata`.
- Host ports: db `5432`, host API `8000`, Vite `5173`, Compose frontend `8080`. Compose `api` is not published.
- `REQUIRED_MODELS="bge-m3 nomic-embed-text qwen3.5:4b gemma3:4b llama3.2"`.
- Containers reach Ollama at `http://host.docker.internal:11434` with `extra_hosts: ["host.docker.internal:host-gateway"]`.
- No ESLint (Biome only). No Playwright, Recharts, tables, models or router modules in B0 (spec §2 non-goals and anti-goals).

## Review Focus

1. **Model names without a tag.** `REQUIRED_MODELS` lists `llama3.2`, Ollama's `/api/tags` reports `llama3.2:latest`. `doctor` must count it present. Pinned in Task 6.
2. **DB host that drops packets** (firewall, wrong IP). Health must answer 503 within a few seconds, not hang. Pinned by the unit test in Task 1 (non-routable address, elapsed < 5 s).
3. **Worker stopped by Compose or watchfiles.** SIGTERM/SIGINT must exit 0 within seconds, not wait for Docker's 10 s kill. Pinned in Task 2.
4. **API process down entirely** (Vite/nginx answer 500/502 HTML, not JSON). The page must say "API unreachable", not crash on JSON parse or stay blank. Pinned in Task 4 (`fetchHealth` contract + manual check).
5. **DB restarted under a running API.** After `docker compose start db` health must return to 200 without restarting the API (`pool_pre_ping`). Pinned in Task 3 verification.

---

### Task 1: Backend package and health endpoint

**Files:**
- Modify: `.gitignore` (line 226 `.vscode/` → `.vscode/*` + `!.vscode/launch.json`; add `node_modules/`)
- Create: `.env.example`
- Create (via `uv init`): `backend/pyproject.toml`, `backend/uv.lock`, `backend/.python-version`, `backend/src/rag_eval/__init__.py`
- Create: `backend/src/rag_eval/db.py`, `backend/src/rag_eval/api.py`
- Test: `backend/tests/unit/conftest.py`, `backend/tests/unit/test_health.py`

**Interfaces:**
- Produces: `rag_eval.db.engine: sqlalchemy.Engine`; `rag_eval.api.app: fastapi.FastAPI` with sync `GET /api/health` (sync because the engine is sync).

- [ ] **Step 1: Repo files.** Edit `.gitignore` as above. Write `.env.example`:

```
POSTGRES_USER=rag
POSTGRES_PASSWORD=rag
POSTGRES_DB=rag_eval
DATABASE_URL=postgresql+psycopg://rag:rag@localhost:5432/rag_eval
OLLAMA_URL=http://localhost:11434
REQUIRED_MODELS="bge-m3 nomic-embed-text qwen3.5:4b gemma3:4b llama3.2"
```

- [ ] **Step 2: Create the project.** In repo root: `uv init --package --vcs none --python 3.12 --name rag-eval backend`. Delete the generated `README.md`, the `[project.scripts]` entry and the `main()` stub in `__init__.py` (leave it empty). Then in `backend/`:
  `uv add fastapi 'uvicorn[standard]' sqlalchemy 'psycopg[binary]' alembic` and `uv add --dev pytest httpx ruff pyright watchfiles`.
  Add to `pyproject.toml`: `[tool.ruff] line-length = 120`, `[tool.ruff.lint] select = ["E", "F", "I", "UP", "B"]`; `[tool.pyright] include = ["src", "tests", "migrations"]`, `venvPath = "."`, `venv = ".venv"`, `typeCheckingMode = "standard"`; `[tool.pytest.ini_options] testpaths = ["tests"]`.

- [ ] **Step 3: Write the failing test.** `tests/unit/conftest.py` sets, at module level, `os.environ["DATABASE_URL"] = "postgresql+psycopg://rag:rag@10.255.255.1:5432/rag"` (hard assignment, not `setdefault`: `task` loads the real `.env`, and unit tests must never reach a DB). `tests/unit/test_health.py`:

```python
def test_health_returns_503_fast_when_db_unreachable():
    start = time.monotonic()
    response = TestClient(app).get("/api/health")
    assert time.monotonic() - start < 5
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert isinstance(body["db"], str) and body["db"]
```

- [ ] **Step 4: Run it.** `cd backend && uv run pytest tests/unit -v` → FAIL (`ModuleNotFoundError: rag_eval.api`).

- [ ] **Step 5: Implement** `db.py` (the engine line from Global Constraints, nothing else) and `api.py`: `app = FastAPI()`, `@app.get("/api/health") def health() -> JSONResponse` running `SELECT 1` via `engine.connect()`; on `sqlalchemy.exc.SQLAlchemyError` return 503 with `db = str(getattr(exc, "orig", None) or exc)` (the driver message, without SQLAlchemy's SQL dump and doc link).

- [ ] **Step 6: Run tests and linters.** `uv run pytest tests/unit -v` → PASS; `uv run ruff check . && uv run ruff format --check . && uv run pyright` → clean.

- [ ] **Step 7: Commit.** `git add .gitignore .env.example backend && git commit -m "feat(backend): rag_eval package with DB-checking /api/health"`

---

### Task 2: Worker and empty Alembic

**Files:**
- Create: `backend/src/rag_eval/worker.py`
- Create (via `alembic init`): `backend/alembic.ini`, `backend/migrations/{env.py,script.py.mako,README}`, `backend/migrations/versions/.gitkeep`
- Test: `backend/tests/unit/test_worker.py`

**Interfaces:**
- Consumes: `rag_eval.db.engine` (Task 1).
- Produces: `rag_eval.worker.main() -> None`, runnable as `python -m rag_eval.worker`; `alembic upgrade head` from `backend/` using `DATABASE_URL`.

- [ ] **Step 1: Write the failing test.**

```python
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_worker_logs_idle_and_exits_cleanly_on_signal(sig):
    proc = subprocess.Popen([sys.executable, "-m", "rag_eval.worker"], stderr=subprocess.PIPE, text=True)
    try:
        assert "worker started, idle" in proc.stderr.readline()
        proc.send_signal(sig)
        assert proc.wait(timeout=5) == 0
    finally:
        proc.kill()
```

- [ ] **Step 2: Run it.** `uv run pytest tests/unit/test_worker.py -v` → FAIL (no module / no log line).

- [ ] **Step 3: Implement `main() -> None`** in `worker.py`: `logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")` (stderr), a `threading.Event` set by SIGTERM and SIGINT handlers, log `worker started, idle`, loop `while not stop.wait(2): pass`, log `worker stopped`. `if __name__ == "__main__": main()`. The worker does not import `db`.

- [ ] **Step 4: Run it.** → PASS (both params).

- [ ] **Step 5: Alembic.** In `backend/`: `uv run alembic init migrations`. In `alembic.ini` delete the `sqlalchemy.url = …` line. In `env.py`: `target_metadata = None`; offline mode uses `url=os.environ["DATABASE_URL"]`; online mode uses `connectable = rag_eval.db.engine` instead of `engine_from_config` (reuse, and no `%`-interpolation trap in `set_main_option`). Add `migrations/versions/.gitkeep`. Ruff-format the generated files.

- [ ] **Step 6: Verify.** `uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest tests/unit` → clean/PASS. (Migration against a real DB is verified in Task 3.)

- [ ] **Step 7: Commit.** `git commit -m "feat(backend): idle worker and empty alembic"`

---

### Task 3: Compose `db` and the host dev loop

**Files:**
- Create: `docker-compose.yml` (db only for now), `Taskfile.yml`

**Interfaces:**
- Consumes: `rag_eval.api:app`, `rag_eval.worker`, Alembic (Tasks 1–2).
- Produces: tasks `setup`, `db:up`, `db:migrate`, `dev`, `dev:api`, `dev:worker`, `test:unit`, `test`. Compose service `db` (Task 5 adds the rest).

- [ ] **Step 1: `docker-compose.yml`.** `name: rag-eval`; service `db`: `image: pgvector/pgvector:pg17`, `environment:` `POSTGRES_USER/PASSWORD/DB: ${…}` (Compose interpolates from `.env`), `ports: ["5432:5432"]`, `volumes: [pgdata:/var/lib/postgresql/data]`, healthcheck `pg_isready -U $${POSTGRES_USER} -d $${POSTGRES_DB}` every 2 s; top-level `volumes: {pgdata: {}}`.

- [ ] **Step 2: `Taskfile.yml`.** `version: '3'`, `dotenv: ['.env']`, tasks per spec §5.6, backend ones with `dir: backend` and `uv run`:
  - `setup`: `uv sync` (dir backend), `[ -f .env ] || cp .env.example .env`, `task: db:up`, `{{.TASK_EXE}} db:migrate` (sub-process so the new `.env` is loaded), `git config core.hooksPath .githooks`. (`npm ci` is added in Task 4.)
  - `db:up`: `docker compose up -d --wait db`. `db:migrate`: `uv run alembic upgrade head`.
  - `dev:api`: `uv run uvicorn rag_eval.api:app --reload --reload-dir src --port 8000` (`--reload-dir` keeps `.venv` out of the watcher). `dev:worker`: `uv run watchfiles "python -m rag_eval.worker" src`.
  - `dev`: `task: db:up`, then `{{.TASK_EXE}} --output=prefixed --parallel dev:api dev:worker`.
  - `test:unit`: `uv run pytest tests/unit`. `test`: `task: test:unit`.

- [ ] **Step 3: Verify setup (twice).** `task setup` → exits 0, alembic prints `Context impl PostgresqlImpl`. Edit a value in `.env`, run `task setup` again → `.env` unchanged, exit 0.

- [ ] **Step 4: Verify the dev loop.** `task dev`; output lines prefixed `[dev:api]`/`[dev:worker]`, worker shows `worker started, idle`.
  - `curl -s -w ' %{http_code}\n' localhost:8000/api/health` → `{"status":"ok","db":"ok"} 200`
  - `docker compose stop db` → same curl gives `503` with a `db` error message within ~2 s.
  - `docker compose start db` → same curl gives `200` again, API not restarted (Review Focus 5).
  - Touch `src/rag_eval/worker.py` → worker restarts (new `worker started, idle`, no traceback). Ctrl-C stops both.

- [ ] **Step 5: Verify tests.** `task test` → PASS (runs with the real `.env` loaded; conftest overrides `DATABASE_URL`).

- [ ] **Step 6: Commit.** `git commit -m "feat: compose db, taskfile setup and dev loop"`

---

### Task 4: Frontend health page

**Files:**
- Create (via create-vite): `frontend/` (react-ts template), then trim
- Create: `frontend/biome.json`; Modify: `frontend/package.json`, `frontend/vite.config.ts`, `frontend/src/main.tsx`, `frontend/src/App.tsx`
- Modify: `Taskfile.yml` (`dev:web`, `setup` gains `npm ci`, `dev` gains `dev:web`)

**Interfaces:**
- Consumes: `GET /api/health` contract (Global Constraints).
- Produces: npm scripts `dev`, `build`, `check`, `fmt`, `typecheck` (Tasks 5 and 7 call them); task `dev:web`.

- [ ] **Step 1: Scaffold.** `npm create vite@latest frontend -- --template react-ts` (decline "install and start now"). Remove ESLint: `eslint.config.js` and every `eslint*`/`typescript-eslint`/`globals` devDependency, the `lint` script. Remove `src/assets/`, `public/vite.svg` (and its `<link>` in `index.html`), `src/App.css`; keep `index.css` only if used. `npm install`, then `npm i -D -E @biomejs/biome && npx biome init`; in `biome.json` set `vcs: {enabled: true, clientKind: "git", useIgnoreFile: true}` so `dist/` and `node_modules/` are skipped. `npm i @tanstack/react-query`.

- [ ] **Step 2: Scripts and proxy.** `package.json` scripts: `check: "biome check ."`, `fmt: "biome format --write ."`, `typecheck: "tsc -b"` (keep template `dev`, `build`). `vite.config.ts`: `server: { proxy: { "/api": "http://localhost:8000" } }`.

- [ ] **Step 3: Page.** `main.tsx` wraps `<App/>` in `QueryClientProvider`. `App.tsx`:
  - `type Health = { status: "ok" | "error"; db: string }`
  - `async function fetchHealth(): Promise<Health>`: `fetch("/api/health")`; status 200 or 503 → `res.json()`; any other status → `throw new Error(\`API unreachable (HTTP ${res.status})\`)` (proxies answer 500/502 HTML when the API is down: Review Focus 4).
  - `useQuery({ queryKey: ["health"], queryFn: fetchHealth, retry: false, refetchInterval: 5000 })` (page follows db stop/start without reload).
  - Renders two lines: **API**: `ok` or the query error message; **DB**: `ok`, the `db` message, or `—` when the API is unreachable. Loading state while pending.

- [ ] **Step 4: Taskfile.** `dev:web`: `npm run dev` with `dir: frontend`; add `dev:web` to `dev`'s parallel list; add `npm ci` (dir frontend) to `setup` after `uv sync`.

- [ ] **Step 5: Verify static checks.** `cd frontend && npm run check && npm run typecheck && npm run build` → all exit 0.

- [ ] **Step 6: Verify in the browser.**
  - `npm run dev` alone (no API running), open `http://localhost:5173` → "API unreachable (HTTP 5xx)", DB `—`, no blank page.
  - `task dev`, open `http://localhost:5173` → API ok, DB ok. `docker compose stop db` → within ~5 s DB shows the error, API ok. `docker compose start db` → back to ok.

- [ ] **Step 7: Commit.** `git add frontend Taskfile.yml && git commit -m "feat(frontend): health page via /api proxy"` (check `git status` shows no `node_modules/` or `dist/`).

---

### Task 5: Full Compose stack

**Files:**
- Create: `backend/Dockerfile`, `backend/.dockerignore`, `frontend/Dockerfile`, `frontend/nginx.conf`, `frontend/.dockerignore`
- Modify: `docker-compose.yml` (add `api`, `worker`, `frontend`), `Taskfile.yml` (`up`, `down`, `logs`)

**Interfaces:**
- Consumes: backend package and Alembic (Tasks 1–2), npm `build` (Task 4).
- Produces: tasks `up`, `down`, `logs`; stack on `http://localhost:8080`.

- [ ] **Step 1: Backend image.** `FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim`, `WORKDIR /app`, deps layer first (`COPY pyproject.toml uv.lock` → `uv sync --frozen --no-dev --no-install-project`), then `COPY . .` → `uv sync --frozen --no-dev`, `ENV PATH="/app/.venv/bin:$PATH"`. `.dockerignore`: `.venv`, `__pycache__`, `.pytest_cache`, `.ruff_cache`, `tests`.

- [ ] **Step 2: Frontend image.** Stage 1 `node:24-alpine`: `npm ci`, `npm run build`. Stage 2 `nginx:alpine`: `dist/` → `/usr/share/nginx/html`, `nginx.conf` → `/etc/nginx/conf.d/default.conf`. `nginx.conf`: `listen 80`; `location / { try_files $uri /index.html; }`; `location /api/ { proxy_pass http://api:8000; }` (no URI part, so `/api/...` reaches FastAPI unchanged). `.dockerignore`: `node_modules`, `dist`.

- [ ] **Step 3: Compose services.** Shared YAML anchor `x-backend: &backend` with `build: ./backend`, `env_file: .env`, `environment: {DATABASE_URL: "postgresql+psycopg://${POSTGRES_USER}:${POSTGRES_PASSWORD}@db:5432/${POSTGRES_DB}", OLLAMA_URL: "http://host.docker.internal:11434"}`, `extra_hosts: ["host.docker.internal:host-gateway"]`, `depends_on: {db: {condition: service_healthy}}`.
  - `api`: `<<: *backend`, `command: sh -c "alembic upgrade head && exec uvicorn rag_eval.api:app --host 0.0.0.0 --port 8000"`, no `ports`, healthcheck `python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"` (makes `--wait` mean "serving").
  - `worker`: `<<: *backend`, `command: python -m rag_eval.worker`, `init: true`.
  - `frontend`: `build: ./frontend`, `ports: ["8080:80"]`, `depends_on: {api: {condition: service_healthy}}` (nginx resolves `api` at start).

- [ ] **Step 4: Taskfile.** `up`: `docker compose up -d --build --wait`; `down`: `docker compose down`; `logs`: `docker compose logs -f`.

- [ ] **Step 5: Verify.** Stop `task dev` first. `task up` → exits 0. `curl -s -w ' %{http_code}\n' localhost:8080/api/health` → `{"status":"ok","db":"ok"} 200`; `curl -s localhost:8080/some/route | grep -q '<div id="root">'` (SPA fallback). Browser `http://localhost:8080` → API ok, DB ok. `docker compose logs worker` shows `worker started, idle`. `time task down` → finishes in well under 10 s (worker honors SIGTERM). Then `task dev` still works on the same db (shared volume).

- [ ] **Step 6: Commit.** `git commit -m "feat: full compose stack (api, worker, nginx frontend)"`

---

### Task 6: `doctor`

**Files:**
- Create: `scripts/doctor.sh` (executable)
- Modify: `Taskfile.yml` (`doctor: scripts/doctor.sh`)

**Interfaces:**
- Consumes: env from Taskfile `dotenv` (`OLLAMA_URL`, `REQUIRED_MODELS`); Compose service `db`.
- Produces: task `doctor`; exit 0 only if all checks pass.

- [ ] **Step 1: Write the script.** Bash, `set -u` and no `set -e` (every check must run). `cd` to repo root from `$0`. Helpers `ok <msg>` (prints `✓ msg`) and `fail <msg> <fix>` (prints `✗ msg` and `  fix: <fix>`, sets a failure flag). Checks and fixes exactly as spec §5.7, with:
  - `OLLAMA_URL` defaults to `http://localhost:11434`; empty `REQUIRED_MODELS` is a failure (fix: `cp .env.example .env`).
  - db: `docker compose exec -T db pg_isready` (fix: `task db:up`).
  - container → Ollama: `docker run --rm --add-host host.docker.internal:host-gateway pgvector/pgvector:pg17 timeout 3 bash -c '</dev/tcp/host.docker.internal/11434'` (the `timeout` bounds a dropping firewall). Fix text: the systemd override from spec §3, verbatim.
  - models: fetch `/api/tags` once; if that failed print one `✗ models: cannot check, Ollama unreachable from host`. Otherwise for each model, a name without `:` is looked up as `<name>:latest` (Review Focus 1), matched with `grep -qF "\"name\":\"$full\""`; fix: `ollama pull <model>`.
  - Exit 1 if any check failed.

- [ ] **Step 2: Verify the failure path.** `docker compose stop db; task doctor` → db line `✗` with `fix: task db:up`, all later checks still printed, exit code non-zero (`echo $?`). Then `task db:up`.

- [ ] **Step 3: Verify the happy path.** `task doctor` → host tools, `.env`, Docker, db, Ollama (host) and every model `✓`, including `llama3.2`. The container → Ollama line is `✗` with the override fix until the host override is applied, `✓` after.

- [ ] **Step 4: Commit.** `git add scripts/doctor.sh Taskfile.yml && git commit -m "feat: task doctor"`

---

### Task 7: `check`, `fmt`, pre-commit hook, VS Code, roadmap

**Files:**
- Create: `.githooks/pre-commit` (executable), `.vscode/launch.json`
- Modify: `Taskfile.yml` (`check`, `fmt`), `docs/roadmap.md` (line 4: "merged into `main`" → "merged into `develop`")

**Interfaces:**
- Consumes: ruff/pyright config (Task 1), npm `check`/`fmt`/`typecheck` (Task 4).
- Produces: tasks `check`, `fmt`.

- [ ] **Step 1: Taskfile.** These tasks span both dirs, so use `uv run --directory backend …` and `npm --prefix frontend run …` instead of `dir:`. `check`: ruff check, ruff format --check, pyright, `npm … check`, `npm … typecheck`. `fmt`: ruff format, `npm … fmt`.

- [ ] **Step 2: Hook.** `.githooks/pre-commit`: bash, `set -e`, `cd "$(git rev-parse --show-toplevel)"`, then ruff check + ruff format --check (backend) and `npm --prefix frontend run check`. `chmod +x`.

- [ ] **Step 3: launch.json.** As spec §5.8: configs `api` (`type: debugpy`, `module: uvicorn`, `args: ["rag_eval.api:app", "--port", "8000"]`) and `worker` (`module: rag_eval.worker`), both `cwd: ${workspaceFolder}/backend`, `envFile: ${workspaceFolder}/.env`, `python: ${workspaceFolder}/backend/.venv/bin/python`; compound `api + worker`. Confirm `git status` shows `.vscode/launch.json` and no other `.vscode` file.

- [ ] **Step 4: Verify.** `task check` and `task test` → exit 0. Hook blocks: add `import os` unused to `backend/src/rag_eval/db.py`, `git add` it, `git commit -m x` → rejected by ruff (F401); revert the change.

- [ ] **Step 5: Commit.** `git add .githooks .vscode/launch.json Taskfile.yml docs/roadmap.md && git commit -m "chore: check/fmt tasks, pre-commit hook, VS Code launch"` (the hook runs on this commit).

- [ ] **Step 6: Acceptance (spec §6), from a clean state.** `task down`; `task setup && task dev` → `http://localhost:5173` ok/ok, `docker compose stop db` shows the DB error, `docker compose start db`. Stop dev; `task up` → `http://localhost:8080` ok/ok; `task down`. `task doctor`, `task check`, `task test` as in Tasks 6–7. In VS Code, launch `api + worker` once and hit a breakpoint in `health()`.
