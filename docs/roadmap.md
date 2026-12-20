# Roadmap — task decomposition

Breaks the v1 design (`docs/superpowers/specs/2026-12-06-rag-eval-platform-design.md`) into development branches.
Each branch is planned in detail in its own session, merged into `develop` when its acceptance check passes, and leaves the repo runnable.

Rules for every branch:
- It adds the `task` commands for what it delivers (the Taskfile grows with the features).
- It adds its own tests in the right tier (unit / integration / e2e).
- `task check` and `task test` are green before merge.

## Dependency graph

```
B0 scaffold-dx
 └─ B1 data-model-import
     ├─ B2 ollama-client ── B3 rag-pipeline ── B4 worker-jobs ──┐
     └─ B5 scoring-retrieval-metrics ───────────────────────────┤
                                                                 ├─ B6 judge-metrics
                                                                 └─ B7 ui-runs ── B8 ui-run-detail ── B9 ui-compare
```
B5 can be developed in parallel with B2–B4 (pure metric functions + scoring storage need only the data model).
B6 and B7 can proceed in parallel once B4 and B5 are merged.
Each branch adds its own Alembic migration for the tables it uses. If B5 is developed in parallel with B4, Alembic gets
two heads: merge them with `uv run alembic merge heads -m "merge"` (in `backend/`).

## Milestones

| Milestone | Branches | What you can do |
|---|---|---|
| **M1: headless lab** | B0–B5 | `task run …` on a subset, `task rescore RUN=…` prints retrieval metrics + latency in the terminal |
| **M2: judged answers** | B6 | correctness, faithfulness, failure categories, auto-scoring after each run |
| **M3: the platform** | B7–B9 | full UI: runs, new run, run detail + failure analysis, compare; e2e tests |

## Branches

### B0 `chore/scaffold-dx` — skeleton and developer loop
- Backend `uv` project (Python 3.12), FastAPI app with `GET /api/health`. Worker entry point that only logs "idle".
- Frontend Vite + React + TS + Biome; page calls `/api/health` through the Vite proxy.
- `docker-compose.yml`: `db` (pgvector), `api`, `worker`, `frontend` (nginx static + `/api` proxy), `extra_hosts` for Ollama.
- Taskfile: `setup`, `dev`, `up`/`down`/`logs`, `check`, `fmt`, `test:unit` (empty suite), `doctor`. `.env.example`, `.githooks/pre-commit`, VS Code launch configs.
- **Done when:** `task setup && task dev` shows health OK in the browser; `task up` does the same in Compose; `task doctor` reports Ollama and models; `task check` green.

### B1 `features/data-model-import` — database and dataset
- SQLAlchemy models + first Alembic migration: passages, questions, subsets (+ ordered membership). Nothing else.
- `task db:reset|shell|revision`, `task data:import` (BioASQ test split + corpus, subsets `dev-20`, `dev-100`, `test-all`).
- `task data:fixture`: fixture generator (fixed seed) + committed fixture (10 questions, relevant passages, 200 distractors).
- Integration test harness: `rag_eval_test` database recreated per session, fixture loaded → `task test:integration`; `task test` = unit + integration.
- **Done when:** import yields 707 questions and 40,181 passages; subsets are deterministic; integration suite runs on the fixture.

### B2 `features/ollama-client` — model access and embeddings
- Thin wrapper over the `ollama` client: embed (batched), chat (`think: false`, `num_ctx`, temperature), returns Ollama timings; warm-up; list models.
- Deterministic fake client for tests.
- Embeddings table + `CREATE EXTENSION vector` (own migration).
- `task data:embed MODEL=…`: embed the corpus once per embedding model; exact vector search query.
- **Done when:** fixture embeds with the fake in tests; `task data:embed MODEL=bge-m3` embeds the full corpus; a search on a known question returns its relevant passage.

### B3 `feat/rag-pipeline` — the system under test
- `answer(question, config) -> (answer, retrieved_chunks, timings)`; run config (embedding model, k, generator, prompt version, `num_ctx`).
- Versioned RAG prompt files (`v1`).
- Runs + run results tables (own migration).
- **Done when:** unit tests with the fake client cover retrieval order, prompt rendering and timings; a manual call with real models answers a BioASQ question.

### B4 `feat/worker-jobs` — running evaluations
- Jobs table (own migration). Jobs queue (`FOR UPDATE SKIP LOCKED`, polling), one job at a time, progress and errors on the job row.
- Run job: ensure embeddings → warm up → retrieve all → generate all; each stage persisted; resume after restart.
- `embeddings.embed_corpus` commits the session it is given after every batch. Decide whether the stage passes the job's session (progress commits with each batch) or a separate one.
- Resume queries ("retrieve: subset questions with no result row", "generate: rows with no answer", both in subset position order) are drafted in B3's `test_resume_queries`: move them into code and point that test at them.
- `task run SUBSET=… EMBED=… K=… GEN=… PROMPT=…` enqueues a run; worker in `task dev` and Compose.
- **Done when:** integration test runs a job on the fixture with the fake client to completion, and resumes correctly after an interruption mid-stage.

### B5 `feat/scoring-retrieval-metrics` — scoring framework + first metrics
- Pure functions: hit@k, MRR, precision@k, recall@k; latency aggregates p50/p95, tokens/s.
- Scoring passes + scores tables (own migration); per-(question, metric) score rows; aggregates computed on read.
- `task rescore RUN=…` runs inline and prints the metric table.
- **Done when:** unit tests pin each metric on hand-computed cases (incl. no relevant retrieved, more relevant than k); `task rescore` prints metrics for a real run. → **M1 reached.**

### B6 `feat/judge-metrics` — LLM-as-judge (the exploration branch)
- Versioned judge prompts; answer correctness (binary + reasoning); faithfulness (supported claims / claims + per-claim reasoning).
- Parse failures: one retry, then `null` score with the error stored, counted as unscored.
- Failure categories (`retrieval_miss` → `hallucination` (< 0.5) → `generation_failure`, wrong answers only).
- A score job kind: widen `jobs_kind`, add `scoring_pass_id`, dispatch on `kind` in `run_once`; a finished run auto-enqueues it.
- `task rescore … JUDGE=… PROMPT=…`.
- **Done when:** unit tests cover parsing, retry/null path and category precedence; a real rescore on `dev-20` produces verdicts with reasoning. Expect several prompt iterations here. → **M2 reached.**

### B7 `feat/ui-runs` — runs list and new run (API + UI)
- Endpoints: list runs with headline metrics and progress, create run, list subsets, models (from Ollama), prompt versions. `task gen:api`.
- Screens: runs list (polling progress, multi-select), new run form.
- e2e harness: separate Compose project + fixture + small models → `task test:e2e`; first flow: create a run, see it complete.
- **Done when:** a run started from the UI completes and shows headline metrics; e2e green.

### B8 `feat/ui-run-detail` — failure analysis (API + UI)
- Endpoints: run detail with aggregates per scoring pass, question table, question drill-down, create scoring pass.
- Screens: run detail (scoring pass selector, filter by failure category, sorting), drill-down (answers, ranked passages with expected ✓ and missed, verdicts + reasoning, timings, exact prompt), re-score action.
- **Done when:** e2e flow filters a run by failure category and opens a drill-down; re-scoring from the UI adds a pass.

### B9 `feat/ui-compare` — comparing runs (API + UI)
- Endpoints: aggregates for N runs (shared questions only, flagged when subsets differ); per-question diff for 2 runs.
- Screen: side-by-side metrics + latency chart; 2-run diff linking to both drill-downs.
- **Done when:** e2e flow compares two runs and opens a diff entry. → **M3 reached.**

## After v1 (not planned)

More hand-made metrics (context precision/recall, answer relevancy), more datasets (RepliQA for chunking experiments, MultiHopRAG), reranker, judge agreement analysis.
