# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

**rag-eval-platform** is a local-first platform for evaluating RAG (Retrieval-Augmented Generation) pipelines.
The platform contains its own RAG pipeline. Users run evaluation jobs over a Q&A dataset with a chosen pipeline
configuration (embedding model, top-k, generator model, prompt), and compare runs in a web UI on quality **and latency**.
All models run locally. No data leaves the machine. Single user, no authentication.

Status: early stage. Items marked **(proposed)** are defaults until the requirements say otherwise.

## Repository layout

```
.
├── frontend/           # Platform UI: datasets, run launcher, results and run comparison
├── backend/            # API, RAG pipeline, evaluation jobs
├── docker-compose.yml  # Runs the whole stack
└── CLAUDE.md
```

- `frontend/` talks to `backend/` only through its HTTP API. It never calls models or the database directly.
- `backend/` owns all model calls, retrieval, scoring and persistence.

## Architecture

```
browser ──> frontend ──HTTP──> backend API ──> job runner ──> RAG pipeline ──> Ollama (host)
                                    │                │              │
                                    └──────> Postgres + pgvector <──┘
```

- **Backend (proposed):** Python + FastAPI.
- **Frontend (proposed):** React + TypeScript + Vite.
- **Storage:** Postgres with the pgvector extension. One database for the corpus + embeddings, datasets, runs and per-sample scores.

### RAG pipeline

The RAG pipeline is a Python package inside `backend/` (`backend/.../rag/`), in the same image. Not a separate container.
- The job runner calls it in-process with a config object. The config is the thing under evaluation.
- Keep a narrow interface: `answer(question, config) -> (answer, retrieved_chunks, timings)`. Nothing else in the backend reaches into pipeline internals,
  so extracting it into a service later stays cheap if a real need appears.

### Evaluation jobs

A run executes **stage by stage over the whole dataset**, not question by question:
1. Ingest: embed the corpus with the run's embedding model. Cache per embedding model, re-use across runs.
2. Retrieve: embed questions, query pgvector.
3. Generate: generator LLM answers every question.
4. Score: deterministic retrieval metrics, then the judge LLM scores every answer.

Reasons: each stage's outputs are persisted, so a failed run resumes and the UI can show progress; and a larger model
that does not share VRAM with the others can be compared without Ollama reloading models on every call.
Long-running work never runs inside a request handler.

### Metrics

- **v1 (simple):**
  - Retrieval, deterministic, by passage ID: hit rate@k, MRR, precision@k. Recall@k is capped by k when a question has more relevant passages than k (up to 157 in BioASQ): report it, but do not rank configs on it alone.
  - Generation: answer correctness vs. the reference answer, judged by the judge LLM with one versioned prompt, binary verdict, temperature 0.
  - Latency, per question: embedding, retrieval, generation (from Ollama's `total_duration`, `prompt_eval_duration`, `eval_duration`, `eval_count`), and tokens/s. Report p50 and p95 per run.
- **Target:** Ragas or DeepEval metrics (faithfulness, answer relevancy, context precision/recall), with Ollama as the LLM backend.
  v1 metrics write to the same per-sample score table, so the frameworks plug in as more metric rows.

## Dataset

**[enelpol/rag-mini-bioasq](https://huggingface.co/datasets/enelpol/rag-mini-bioasq)**: the cleaned version of `rag-datasets/rag-mini-bioasq` (dead "nan" passages filled, duplicates removed, passage IDs fixed). License CC-BY-2.5. Biomedical (PubMed abstracts).

| Config | Split | Rows | Fields |
|---|---|---|---|
| `question-answer-passages` | `test` / `train` | 707 / 4012 | `id`, `question`, `answer`, `relevant_passage_ids` (list of int) |
| `text-corpus` | `test` | 40,181 | `id`, `passage` |

- The corpus is already split into passages, and ground truth is by passage ID. A retrieved passage is a hit when its ID is in `relevant_passage_ids`.
- Consequence: chunking is fixed by the dataset. Each passage is stored as one chunk with its original ID. Do not re-chunk it.
- Evaluate on the `test` split. Use a subset (for example 100 questions) for fast iteration; the corpus is always ingested in full.

Later candidates: [ServiceNow/repliqa](https://huggingface.co/datasets/ServiceNow/repliqa) (fictional docs, text ground truth, lets chunking vary), [yixuantt/MultiHopRAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) (multi-hop).

## Local models

Ollama runs on the **host**, not in Docker (AMD RX 9070, ROCm; GPU passthrough to containers is fragile).
Hardware budget: **16 GB VRAM, 32 GB RAM** (OS, IDE, browser and the Docker stack use ~10–12 GB of RAM).

Goal: light models with low latency. The default set fits in VRAM **all at once** (~8 GB + KV cache), so no model reloads between stages.

| Role | Model | Size | Status |
|---|---|---|---|
| Embeddings | `bge-m3` | 1.2 GB | installed. 1024 dims. Off the latency path: corpus embedding is one-off, a query embeds in milliseconds |
| Embeddings (light alternative) | `nomic-embed-text` | 274 MB | to pull. 768 dims. Compare against `bge-m3` as a run config |
| Generator | `qwen3.5:4b` | 3.3 GB | to pull |
| Judge | `gemma3:4b` | 3.4 GB | to pull. Different family from the generator, to reduce self-preference bias |
| Smoke tests | `llama3.2` (3B) | 2.0 GB | installed |
| Heavier comparison | `qwen3.5:9b` | 6.6 GB | installed. Use to measure quality vs. latency trade-off |

Latency rules:
- **Turn off thinking** for Qwen3.5 (`think: false` in the Ollama API). Reasoning tokens multiply generation time.
- Set `num_ctx` explicitly. BioASQ passages are abstracts: top-5 fits in 4096 tokens. Large defaults waste VRAM on KV cache.
- Keep models loaded: `OLLAMA_MAX_LOADED_MODELS=3` and a long `keep_alive` on the host. A cold load costs seconds and pollutes latency numbers: warm up each model before a run's timed stage.
- Judge output: one short JSON verdict, small `num_predict`.
- A 4B judge is noisy. Spot-check its verdicts on a sample before trusting a run comparison.

Model names are configuration (env vars and per-run config), never hard-coded: comparing models is the point of the platform.
Do not use the same model as generator and judge in a reported comparison.

## Docker Compose

- Services: `frontend`, `backend`, `db` (`pgvector/pgvector` image). Ollama is external (host).
- The backend reaches Ollama at `http://host.docker.internal:11434`. Add `extra_hosts: ["host.docker.internal:host-gateway"]` to the backend service (needed on Linux).
- On the host, Ollama must listen on all interfaces for containers to reach it: `OLLAMA_HOST=0.0.0.0` in the Ollama systemd service.
- Configuration lives in `.env` (git-ignored). Keep `.env.example` up to date.

```bash
docker compose up --build      # start the stack
docker compose logs -f backend # follow backend / job logs
docker compose down            # stop
```

## Conventions

- Keep it simple: no abstractions, services or config options until a real need exists.
- Reproducibility: every run stores the dataset and subset, model names, prompts and parameters used.
- LLM prompts (RAG and judge) live in versioned files in `backend/`, not inline strings.
- Tests: `pytest` in `backend/`. Metric and scoring logic must have tests. Model calls are mocked in unit tests.
