# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

**rag-eval-platform** is a personal lab: a hand-made evaluation platform for RAG (Retrieval-Augmented Generation).
The platform contains its own RAG pipeline. The user runs evaluation jobs, compares runs side by side, and analyzes failed answers through metrics.

- **Hand-made is the point.** All metrics are implemented here, by hand. Do not import Ragas, DeepEval or similar evaluation libraries; their published metric definitions are reference material only.
- Single user, local only, no authentication. No data leaves the machine.
- Not a product: no polish beyond what makes the lab comfortable to use.

## Tech stack

| Area | Choice |
|---|---|
| Backend | Python 3.12, `uv`, FastAPI, SQLAlchemy 2 + Alembic, `pgvector` (Python), official `ollama` client, `datasets` (one-off HF import) |
| Backend tooling | `pytest`, ruff (lint + format), pyright |
| Frontend | React + TypeScript + Vite, TanStack Query, Recharts, npm |
| Frontend tooling | Biome (lint + format), `tsc`, Playwright (e2e, in `frontend/e2e/`) |
| Task runner | go-task (`Taskfile.yml`) |
| Database | Postgres + pgvector (`pgvector/pgvector` image) |
| Models | Ollama on the host |
| Orchestration | Docker Compose |

## Repository layout

```
.
├── frontend/           # React app: runs, run detail, failure analysis, comparison
├── backend/            # FastAPI API, worker, RAG pipeline, metrics (one image)
├── docker-compose.yml
└── CLAUDE.md
```

- `frontend/` talks to the API only. It never calls models or the database directly.
- `backend/` owns all model calls, retrieval, scoring and persistence.

## Architecture

```
browser ──> frontend ──HTTP──> api ──(jobs table)──> worker ──> RAG pipeline ──> Ollama (host)
                                │                       │             │
                                └────────> Postgres + pgvector <──────┘
```

- **api** and **worker** are the same backend image with different commands.
- **Job queue = a Postgres table.** The API inserts a job row; the worker claims it with `SELECT ... FOR UPDATE SKIP LOCKED`. No Redis, no Celery.
- **One job at a time.** The GPU is the bottleneck; parallel jobs only distort latency numbers.
- **One worker at a time.** The worker holds a Postgres advisory lock for its whole life; a second worker (e.g. `task dev` and `task up` on the shared DB) logs `waiting for the worker lock` and waits. Don't run `task up`'s worker while developing worker code: during a `watchfiles` restart it can take the job over with the image's older code.
- The worker is a separate process so jobs survive API restarts and dev auto-reload. Long-running work never runs in a request handler.

### RAG pipeline

A Python package inside `backend/`. The worker calls it in-process with a config object; the config is the thing under evaluation.
Narrow interface (`rag_eval/pipeline.py`):
- `retrieve(session, client, config, question) -> Retrieval`
- `generate(client, config, question, passages) -> Generation`
- `answer(session, client, config, question) -> (Retrieval, Generation)`

A run executes `retrieve` over the whole subset, stores, then `generate`, so the stages are public; callers warm up with `warm_up(client, config)`.
Nothing else reaches into pipeline internals.

### Runs and scoring are separate

- A **run** = a fixed config applied to a named question subset. It produces and stores, per question: retrieved passage IDs with rank and score, the full prompt sent, the answer, and timings. A run's outputs are never regenerated.
- Run config: embedding model, top-k, generator model, RAG prompt version.
- A **scoring pass** = metrics computed over a stored run, with a chosen judge model and judge prompt version. A run can have many scoring passes. Changing a metric means re-scoring, not re-running, so comparisons stay fair.
- Run execution is stage by stage over the whole subset (ingest → retrieve → generate), then scoring. Each stage's output is persisted, so a failed job resumes and the UI shows progress.
- **Subsets** are named, fixed lists of question IDs (for example `dev-100`). Runs on the same subset are directly comparable.

### Metrics (v1, all hand-made)

| Metric | Kind | Answers |
|---|---|---|
| hit@k, MRR, precision@k, recall@k | deterministic, by passage ID | Did retrieval find the right passages, at what rank? |
| Answer correctness | judge LLM vs. reference answer | Is the answer right? |
| Faithfulness | judge LLM: claims in the answer supported by the retrieved passages | Did the model make things up? |
| Latency | from `run_results` timings: embed, search and generation wall ms, prompt-eval and eval ms, tokens/s (Σ eval tokens / Σ eval time) | p50/p95 per run (linear interpolation) |

- Recall@k is capped by k when a question has more relevant passages than k (up to 77 in the test split): report it, do not rank configs on it alone.
  Precision@k is capped by |R| / k when a question has fewer relevant passages than k. `task rescore` prints both ceilings.
- Store the judge's reasoning with every verdict: failure analysis needs it.
- **Failure categories** (derived per question, used as UI filters):
  - retrieval miss: no relevant passage retrieved, answer wrong
  - hallucination: low faithfulness
  - generation failure: relevant passage retrieved, answer faithful, but wrong
- Quality metrics go in one per-sample score table (scoring pass × question × metric, cutoff in the name, e.g. `hit@5`), so new metrics are new rows.
  Latency and the overflow count are computed from `run_results` on read.

### UI

1. **Runs list**: config, status/progress, headline metrics; select runs to compare; start a new run.
2. **New run**: subset, embedding model, k, generator, prompt version.
3. **Run detail**: aggregate metrics and latency percentiles; question table filterable by failure category.
   Question drill-down: question, reference and generated answer, retrieved passages in rank order with expected ones marked, judge verdicts and reasoning, timings, exact prompt.
4. **Re-score**: new scoring pass on an existing run (judge model, judge prompt version).
5. **Compare**: aggregate metrics for N runs side by side; per-question diff for exactly 2 runs (right in A / wrong in B, and the reverse).

## Dataset

**[enelpol/rag-mini-bioasq](https://huggingface.co/datasets/enelpol/rag-mini-bioasq)**: cleaned version of `rag-datasets/rag-mini-bioasq`. License CC-BY-2.5. Biomedical (PubMed abstracts).

| Config | Split | Rows | Fields |
|---|---|---|---|
| `question-answer-passages` | `test` / `train` | 707 / 4012 | `id`, `question`, `answer`, `relevant_passage_ids` (list of int) |
| `text-corpus` | `test` | 40,181 | `id`, `passage` |

- Ground truth is by passage ID: a retrieved passage is a hit when its ID is in `relevant_passage_ids`.
- Chunking is fixed by the dataset: one passage = one chunk, original ID kept. Do not re-chunk.
- Evaluate on the `test` split. The corpus is always ingested in full; embeddings are cached per embedding model.

Later candidates: [ServiceNow/repliqa](https://huggingface.co/datasets/ServiceNow/repliqa) (lets chunking vary), [yixuantt/MultiHopRAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG).

## Local models

Ollama runs on the **host**, not in Docker (AMD RX 9070, ROCm; GPU passthrough to containers is fragile).
Hardware budget: **16 GB VRAM, 32 GB RAM** (OS, IDE, browser and the Docker stack use ~10–12 GB of RAM).
The default set fits in VRAM all at once (~8 GB + KV cache).

| Role | Model | Size |
|---|---|---|
| Embeddings (default) | `bge-m3` | 1.2 GB, 1024 dims |
| Embeddings (light) | `nomic-embed-text` | 274 MB, 768 dims |
| Generator (default) | `qwen3.5:4b` | 3.3 GB |
| Generator (heavier comparison) | `qwen3.5:9b` | 6.6 GB |
| Judge | `gemma3:4b` | 3.4 GB, different family from the generator |
| Smoke tests | `llama3.2` (3B) | 2.0 GB |

Latency rules:
- Turn off thinking for Qwen3.5 (`think: false`).
- Set `num_ctx` explicitly (4096 fits top-5 BioASQ abstracts).
- Keep models loaded (`OLLAMA_MAX_LOADED_MODELS=3`, long `keep_alive`) and warm up each model before a timed stage.
- Judge output: short JSON verdict + reasoning, temperature 0.
- A 4B judge is noisy: spot-check verdicts before trusting a comparison.

Model names are configuration, never hard-coded. Do not use the same model as generator and judge in a reported comparison.

## Docker Compose

- Services: `frontend`, `api`, `worker`, `db`. Ollama is external (host).
- `api` and `worker` reach Ollama at `http://host.docker.internal:11434`; both need `extra_hosts: ["host.docker.internal:host-gateway"]` (Linux).
- On the host, Ollama must listen on all interfaces: `OLLAMA_HOST=0.0.0.0` in the Ollama systemd service.
- Configuration lives in `.env` (git-ignored). Keep `.env.example` up to date.

```bash
docker compose up --build       # start the stack
docker compose logs -f worker   # follow job logs
docker compose down             # stop
```

## Developer experience

DX is a priority. Everything goes through `task` (go-task, `Taskfile.yml` at the repo root).
Design: `docs/superpowers/specs/2026-12-06-rag-eval-platform-design.md`. Work breakdown and branch order: `docs/roadmap.md`.

**Dev loop: app on the host, only Postgres in Docker.** `task dev` runs db + api (`uvicorn --reload`, :8000) + worker (`watchfiles`) + Vite (:5173, proxies `/api`).
On the host, Ollama is at `http://localhost:11434`. Full Compose (`task up`) is for e2e and "real" runs; it shares the `db` volume with host dev.

```bash
task setup             # deps, .env, db, migrations, git hook, Playwright
task doctor            # Docker, db, Ollama (host + container), models pulled
task dev               # start everything for development
task data:import       # BioASQ into the dev DB + standard subsets
task data:embed MODEL=bge-m3
task run SUBSET=dev-20 EMBED=bge-m3 K=5 GEN=qwen3.5:4b PROMPT=v1   # queue a run; the worker runs it
task jobs              # last 20 jobs: status, stage, progress, error
task jobs:retry JOB=7  # queue a failed job again (resumes where it stopped)
task rescore RUN=7     # score a finished run, print metrics (B6 adds JUDGE=)
task test:unit         # no DB, no Ollama
task test:integration  # real Postgres test DB + fixture, fake Ollama client
task test:e2e          # Playwright on the full Compose stack + fixture + real small models
task check             # ruff, pyright, Biome, tsc
task ci                # what GitHub Actions runs: check + all tests
task gen:api           # OpenAPI → TypeScript types for the frontend
```

- **Fixture dataset** (committed): ~10 BioASQ questions + their relevant passages + ~200 distractors. Used by integration and e2e tests.
- Unit and integration tests use a deterministic fake Ollama client, never the real one. Only e2e touches real models, and asserts flow, not scores.
- After changing an API route or schema, run `task gen:api`: the frontend must use the generated types.
- Pre-commit hook (`.githooks/pre-commit`) runs ruff and Biome.

## Conventions

- Keep it simple: no abstractions, services or config options until a real need exists.
- Reproducibility: every run and scoring pass stores the subset, model names, prompt versions and parameters used.
- LLM prompts (RAG and judge) live in versioned files in `backend/`, not inline strings. Changing a prompt means a new version, never an edit in place.
- Metric logic must have tests. Model calls are mocked in unit tests.
