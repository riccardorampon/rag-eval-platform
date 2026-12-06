# RAG Eval Platform — v1 Design

Date: 2026-12-06. Status: draft for approval.
Companion: `CLAUDE.md` (repo guide; kept in sync with this document).

## 1. Intent

A personal lab: a hand-made platform to evaluate a RAG pipeline that lives in the same repo.
The owner wants to (1) run evaluation jobs, (2) compare runs side by side, (3) analyze failed answers through metrics.
Hand-made is the point: every metric is written here, to understand it. Developer experience is a first-class priority:
the inner loop "change a metric / prompt / config → see the effect" must be fast.

## 2. Goals, non-goals, anti-goals

**Goals (v1)**
- Run a configured RAG pipeline over a named subset of BioASQ questions, with progress.
- Score runs with hand-made metrics: retrieval (hit@k, MRR, precision@k, recall@k), answer correctness, faithfulness, latency.
- Re-score stored runs with a different judge model or judge prompt version, without regenerating answers.
- Classify each failed question into a failure category and filter by it.
- Compare N runs on aggregate metrics; diff exactly 2 runs per question.
- Fast, scripted developer loop: `task` commands for dev, tests (unit, integration, e2e), checks, data, rescoring.

**Non-goals (v1)**
- Authentication, multi-user, deployment beyond local Docker Compose.
- Importing Ragas, DeepEval or any evaluation library.
- Variable chunking (BioASQ is pre-chunked), rerankers, query rewriting, hybrid search.
- Multiple datasets or dataset upload in the UI.
- Cloud models, CI, visual polish.

**Anti-goals (failure even if it works)**
- Metrics that are black boxes: every score must be traceable to stored inputs and judge reasoning.
- Unfair comparisons: runs on different questions, or answers silently regenerated between scorings.
- Latency numbers polluted by cold model loads or concurrent jobs.
- A slow inner loop: needing the full 40k-passage corpus, or the browser, to test a metric change.

## 3. Constraints

- Hardware: AMD RX 9070 (16 GB VRAM, ROCm), 32 GB RAM. Ollama runs on the host, not in Docker.
- Default models fit in VRAM together: `bge-m3` (1.2 GB), `qwen3.5:4b` (3.3 GB), `gemma3:4b` (3.4 GB). All pulled.
- Host tools present: go-task 3.54, uv 0.9, Node 24 + npm. (No pnpm.)
- Dataset: `enelpol/rag-mini-bioasq` — 707 test questions (`id`, `question`, `answer`, `relevant_passage_ids: list[int]`), corpus of 40,181 passages (`id`, `passage`). Up to 157 relevant passages per question.

## 4. Approaches considered

**Job execution**
- **A. Separate worker process, Postgres table as queue — chosen.** Same image as the API. Jobs survive API restarts and dev auto-reload; no extra infrastructure.
- B. Background task inside the API — rejected: every backend save kills the running job.
- C. Celery/RQ + Redis — rejected: a framework and a service to manage one job at a time.

**Frontend**
- **A. React + TypeScript + Vite — chosen.** Largest ecosystem for tables and charts.
- B. Svelte — smaller ecosystem. C. Server-rendered HTMX — breaks the requested frontend/backend split.

**Dev loop**
- **A. App processes on the host, only Postgres in Docker — chosen.** Fastest reload, debugger works directly, Ollama at `localhost`. Full Compose is used for e2e and "real" runs.
- B. Everything in Compose with `docker compose watch` — rejected: slower reload, awkward debugging.

**RAG pipeline placement**: a package inside the backend (chosen) vs a separate container (rejected: no isolation gain, the heavy compute is in Ollama; an in-process config object is simpler than an HTTP contract).

**Metrics**: hand-written (chosen, it is the point) vs Ragas/DeepEval (rejected).

## 5. Decided design

### 5.1 Stack

Backend: Python 3.12 (`uv`, `.python-version`), FastAPI, SQLAlchemy 2 + Alembic, `pgvector`, official `ollama` client, `datasets` (import only), `pytest`.
Frontend: React + TypeScript + Vite, TanStack Query, Recharts, Biome, Playwright (e2e).
Database: Postgres + pgvector (`pgvector/pgvector` image). Orchestration: Docker Compose. Task runner: go-task (`Taskfile.yml` at repo root).

### 5.2 Processes

| Process | Dev (host) | Compose |
|---|---|---|
| `db` | Docker (compose `db` service only), port 5432 | `db` |
| `api` | `uvicorn --reload`, port 8000 | `api` |
| `worker` | `watchfiles` restarts it on code change | `worker` (same image as `api`) |
| `frontend` | Vite dev server, port 5173, proxies `/api` → 8000 | static build served by nginx, proxies `/api` → `api` |
| Ollama | host, `localhost:11434` | host, via `host.docker.internal` + `extra_hosts: host-gateway`; requires `OLLAMA_HOST=0.0.0.0` |

Same-origin `/api` proxy in both modes: no CORS configuration.

### 5.3 Domain model

- **Passage**: BioASQ passage, original integer ID kept. One passage = one chunk.
- **Embedding**: (embedding model, passage) → vector. Computed once per embedding model, reused by every run.
- **Question**: BioASQ question with reference answer and relevant passage IDs.
- **Subset**: named, fixed, ordered list of question IDs (e.g. `dev-20`, `dev-100`, `test-all`). Created by a task/CLI, deterministic (seeded sample), immutable once used by a run.
- **Run**: config (embedding model, top-k, generator model, RAG prompt version, `num_ctx`) + subset. Per question it stores: retrieved passages (ID, rank, similarity score), the full prompt sent, the answer, timings. Never regenerated.
- **Scoring pass**: run + judge model + judge prompt versions. Per (question, metric) it stores a value and details (judge verdict, reasoning, raw judge output). Many passes per run.
- **Job**: queue row (kind: `run` | `score`, target ID, status, current stage, progress, error, timestamps).

### 5.4 Run execution (worker)

1. Claim the oldest queued job with `SELECT … FOR UPDATE SKIP LOCKED`; poll every ~2 s. One job at a time.
2. **Run job**, stage by stage over the whole subset, each stage's output persisted before the next:
   - ensure embeddings exist for the run's embedding model (embed the corpus if missing, batched);
   - warm up models, then retrieve for all questions;
   - generate for all questions.
   A restarted job resumes from the first question without stored output for the current stage.
3. **Score job**: compute metrics for every question of the run, persist, then aggregates are computed on read.
4. A finished run job automatically enqueues one score job with the default judge config.

### 5.5 Metrics (hand-made, v1)

- **Retrieval (deterministic)**: hit@k (≥1 relevant in top-k), MRR (1/rank of first relevant, 0 if none), precision@k, recall@k (relevant retrieved / total relevant; capped by k — shown, not used for ranking).
- **Answer correctness**: judge compares the generated answer with the reference answer. Binary verdict + short reasoning, JSON output, temperature 0.
- **Faithfulness**: judge checks whether the answer's claims are supported by the retrieved passages. Score in [0, 1] (supported claims / claims) + per-claim reasoning.
- **Latency** (per question): query embedding ms, retrieval ms, generation ms (wall clock + Ollama `prompt_eval_duration`, `eval_duration`, `eval_count`), tokens/s. Aggregates: p50, p95.
- **Failure category** (only for incorrect answers; first match wins):
  1. `retrieval_miss`: no relevant passage in top-k;
  2. `hallucination`: faithfulness below a threshold constant (default 0.5);
  3. `generation_failure`: otherwise (right passages retrieved, answer faithful, still wrong).

The exact judge prompts are part of the exploration and are expected to change; they live in versioned files and every change is a new version.

### 5.6 UI

1. **Runs list**: config summary, status/progress (polling), headline metrics (hit@k, correctness, p50 latency). Multi-select → Compare. Button → New run.
2. **New run**: subset, embedding model, k, generator model, RAG prompt version. Model lists come from Ollama (`/api/tags`), prompt versions from the backend.
3. **Run detail**: scoring pass selector; aggregate metrics + latency percentiles; question table with metric columns, filter by failure category, sort by any column.
   **Question drill-down**: question, reference and generated answer, retrieved passages in rank order with expected ones marked ✓ and expected-but-missed listed, judge verdicts + reasoning, timings, exact prompt.
4. **Re-score**: from run detail; pick judge model and judge prompt versions → enqueues a score job.
5. **Compare**: N runs → aggregate metrics side by side, with a latency chart. Exactly 2 runs → per-question diff: correct in A / wrong in B, and the reverse, each linking to both drill-downs.
   Runs on different subsets: aggregates compare only shared questions, and the UI says so.

### 5.7 Developer experience

**Taskfile (go-task) at the repo root.** Main tasks:

| Task | Does |
|---|---|
| `setup` | install backend (`uv sync`) and frontend (`npm ci`) deps, copy `.env.example` → `.env` if missing, start `db`, migrate, set `git config core.hooksPath .githooks`, install Playwright browser |
| `doctor` | checks: Docker up, db reachable, Ollama reachable from host **and** from a container, required models pulled, `.env` present |
| `dev` | `db` up + api (reload) + worker (watchfiles) + Vite, in parallel |
| `db:up` / `db:migrate` / `db:reset` / `db:shell` / `db:revision` | database lifecycle (`db:reset` drops and recreates the dev database) |
| `data:import` | download BioASQ (test split + corpus) into the dev DB; create standard subsets (`dev-20`, `dev-100`, `test-all`) |
| `data:embed MODEL=…` | embed the corpus for one embedding model |
| `run CONFIG…` / `rescore RUN=… JUDGE=…` | CLI: start a run, or re-score inline in the terminal and print the metric table (no browser needed) |
| `gen:api` | export the FastAPI OpenAPI schema and generate TypeScript types for the frontend |
| `test:unit` | pytest, no DB, no Ollama (model calls faked) |
| `test:integration` | pytest against a real Postgres test database (`rag_eval_test`, recreated per session, loaded with the fixture), model calls faked |
| `test:e2e` | Playwright against the full Compose stack under a separate project name and volume, loaded with the fixture, real Ollama with the smallest models |
| `test` | unit + integration |
| `check` | ruff lint + format check, pyright, Biome, `tsc --noEmit` |
| `fmt` | ruff format + Biome format |
| `up` / `down` / `logs` | full Compose stack |

**Fixture dataset**, committed to the repo: ~10 BioASQ questions, their relevant passages, ~200 distractor passages, generated once by a script with a fixed seed. Used by integration and e2e tests; small enough to embed in seconds.

**Fakes**: unit and integration tests replace the Ollama client with a deterministic fake (fixed embeddings derived from text, canned answers and judge JSON). No HTTP mocking library.

**e2e scope**: flow only, not scores — start a run on the fixture subset, see it complete, open run detail, filter by a failure category, open a drill-down, compare two runs. Models: `nomic-embed-text`, `llama3.2` as both generator and judge (the "different family" rule applies to reported comparisons, not to flow tests).

**Git hook**: `.githooks/pre-commit` runs the fast part of `check` (ruff, Biome). Plain script, no extra tool.

**VS Code**: launch configs for `api` and `worker` (debugpy), and a compound config for both.

## 6. Calls made for the builder (correct if wrong)

- Jobs table separate from runs/scoring passes; worker polls (no LISTEN/NOTIFY).
- Frontend polls job progress with TanStack Query `refetchInterval` (no SSE/WebSocket).
- Exact vector search (no ANN index): 40k passages is small, and exact results keep retrieval metrics free of index-approximation noise. Upgrade path: per-model HNSW expression index if retrieval latency matters.
- Failure categories only for incorrect answers, in the precedence order above.
- A finished run auto-enqueues a score job with the default judge.
- Rescore CLI runs inline (not via the worker), for the fastest metric loop. The `run` CLI enqueues a job for the worker (runs are long).
- Judge output that fails to parse: one retry, then the score is stored with value `null` and the error in details; excluded from aggregates and counted as "unscored" in the UI. A job never crashes on one bad judge reply.
- Host dev and the full Compose stack share the same `db` service and volume, so imported data and runs are visible in both. e2e uses a separate Compose project and volume.
- e2e tests live in `frontend/e2e/`.
- npm, not pnpm (already installed).

## 7. Left to the builder

- Table and column names, API routes and payload shapes, frontend component structure.
- Exact judge prompts (v1 versions), batch sizes, polling intervals, fake-client internals.
- How embeddings for different dimensions are stored (e.g. untyped `vector` column with exact search, or one table per model).
