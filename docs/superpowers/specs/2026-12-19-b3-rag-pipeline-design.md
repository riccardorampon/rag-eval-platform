# B3 `rag-pipeline` — Design

Date: 2026-12-19. Status: draft for approval.
Parent: `docs/superpowers/specs/2026-12-06-rag-eval-platform-design.md` (v1 design, §5.3–5.6), `docs/roadmap.md` (B3 entry),
`docs/superpowers/specs/2026-12-13-b2-ollama-client-design.md` (wrapper, search, fake).
Branch: `features/rag-pipeline`, from `develop` after the B2 merge (`fb710ee`), merged into `develop`.

## 1. Intent

B3 builds the system under test: one question in, then retrieval, prompt, answer, with timings. After B3:
- a run config names everything that shapes an answer (embedding model, k, generator, prompt version, `num_ctx`,
  temperature);
- two stage functions, `retrieve` and `generate`, and `answer()` that composes them, run one question;
- the RAG prompt lives in versioned TOML files, starting with `v1`, and a test makes a released version uneditable;
- the `runs` and `run_results` tables can hold a run's outputs, filled stage by stage, so B4 can resume;
- `task ask` answers one BioASQ question with real models and prints what it retrieved, the answer and the timings.

B4 runs the stages over a subset and writes the tables. B5 and B6 read what B3 stores and never regenerate it.

## 2. Goals, non-goals, anti-goals

**Goals**
- `rag_eval/pipeline.py`: `RunConfig`, `Retrieval`, `Generation`, `retrieve`, `generate`, `answer`, `warm_up`,
  `render`, `prompt_versions`, `passage_texts`, `context_overflow`, and a CLI.
- `rag_eval/prompts/rag/v1.toml`.
- `Run` and `RunResult` models and one new Alembic revision.
- `task ask`.

**Non-goals (later branches)**
- B4: the jobs table, the worker loop, enqueuing (`task run`), progress, inserting `runs` and `run_results` rows,
  ensuring corpus embeddings exist, resume orchestration. B3 only makes resume possible through its table shape.
- B5: retrieval metrics, latency aggregates (p50/p95), tokens/s, scoring tables, an overflow count per run.
- B6: judge prompts and judge calls. B7+: API endpoints and UI.

**Anti-goals**
- A test that calls the real Ollama, or a unit test that needs the DB.
- An answer that can't be traced back to exactly what was sent: messages, models, prompt version, parameters.
- A released prompt version whose file changes after release.
- Latency distorted by the pipeline: a warm-up at a different `num_ctx` than the timed call, or a system message that
  varies between questions (it defeats Ollama's prefix cache, see §3).
- A context overflow that goes unnoticed, or a config whose overflowing questions drop out of its metrics.
- A manual answer built on a partly embedded corpus that looks plausible.

## 3. Constraints (checked on 2026-12-19, not from memory)

- **Code B3 builds on** (`develop` at `fb710ee`):
  - `llm.chat(client, model, messages: list[dict[str, str]], *, num_ctx, temperature) -> (str, Timings)` always
    sends `think=False`, `stream=False`, `options={"num_ctx", "temperature"}`, `keep_alive="30m"`.
  - `llm.Timings` is a frozen dataclass: `wall_ms`, `total_ms`, `load_ms`, `prompt_eval_ms`, `prompt_eval_count`,
    `eval_ms`, `eval_count` (all ms floats or int counts, `None` when Ollama doesn't report them; embed has no `eval_*`
    and no `prompt_eval_ms`).
  - `llm.warm_up_embedding(client, model)`, `llm.warm_up_chat(client, model, num_ctx)`, `llm.canonical(model)`.
  - `embeddings.embed_query(client, model, text) -> (vector, Timings)` applies `canonical` and the query prefix.
  - `embeddings.search(session, model, vector, k) -> list[Hit(passage_id, score)]`: exact cosine, descending score,
    ties by `passage_id`. It does **not** check that the model is fully embedded.
  - `FakeOllama.chat` returns the fixed `reply`; `prompt_eval_count` = words in all messages, `eval_count` = words in
    `reply`, durations 1 ms per prompt word and 2 ms per reply word, `load_duration` 1 ms. `chat(messages=[])` returns
    `done_reason="load"`. Every call is appended to `fake.calls` as `(name, kwargs)`.
  - Integration harness: `rag_eval_test`, fixture loaded (10 questions, 223 passages, subset `fixture`), each test in a
    savepoint session; `embed_corpus`'s per-batch commits stay inside the outer transaction. B2 pinned question 2565
    ("Does armodafinil improve fatigue of glioma patients?", 1 relevant passage) as rank 1 under the fake.
  - Migration head: `782387c5eb28` (embeddings). `test_migrations.py` runs `upgrade head`, `alembic check`,
    `downgrade base` (only `alembic_version` left), `upgrade head`.
  - The backend image copies all of `backend/` except `tests/` and installs it, so files beside the code ship.
  - Unit tests run with an unroutable `DATABASE_URL`; no tier has `__init__.py`, so test file basenames must differ
    across tiers.
- **Ollama 0.30.10, measured on the host with `llama3.2`:**
  - A prompt longer than `num_ctx` is **cut from the front**: the system message is lost and the model ignores its
    instructions. `prompt_eval_count` comes back as exactly `num_ctx − 1` (511 at `num_ctx` 512). The same prompt at
    `num_ctx` 8192 reported 3547 and followed the instructions.
  - `prompt_eval_count` always counts the full prompt, even when a prefix is cached. `prompt_eval_duration` does not:
    a 637-token prompt took 2,061 ms cold and 43–90 ms once the shared system prefix was cached. A fixed, first
    system message gives every question the same cache benefit.
- **Corpus**: passage length median 1,455 chars, p95 2,356, max 33,420. Top-5 usually fits in 4096 tokens;
  overflow is a long-tail case, and more likely with larger k.
- **Dev DB today**: `bge-m3:latest` has 256 of 40,181 passages embedded. Full embedding takes about 3 h on the CPU
  (B2 §3).

## 4. Approaches (decided in conversation)

1. **Interface.**
   - **Chosen: two stage functions plus `answer()`.** `retrieve` (DB + embedding) and `generate` (no DB) are public;
     `answer` calls both. B4 runs `retrieve` for every question, stores, then `generate` for every question. The
     narrow interface of CLAUDE.md becomes three functions, all taking the config.
   - Rejected: only `answer()` (forces B4 to go question by question, breaking stage-by-stage execution and warm-up).
     Batch functions over a subset (B4's orchestration and resume leaking into B3).
2. **Result table.**
   - **Chosen: one `run_results` row per (run, question), filled in two steps.** The retrieve stage inserts it with
     `passage_ids bigint[]` and `scores float8[]` (index = rank − 1) and retrieval timings; the generate stage sets
     messages, answer and generation timings. Retrieval is done when the row exists; generation is done when `answer`
     is not null. Passage text is not copied: passages are immutable, and the exact messages are stored.
   - Rejected: separate retrieval and generation tables (two models, joins everywhere). A child table of passages per
     rank (GROUP BY for every metric, "done" means "has k rows").
3. **Run config.**
   - **Chosen: a frozen `RunConfig` dataclass, mapped one-to-one to typed columns on `runs`.** Model names are
     canonical. Temperature is a field with default 0.0 that nothing exposes, so it's stored like the rest.
   - Rejected: JSONB config (no typed filters for B7/B9; keys don't change often enough to pay off). Temperature as a
     module constant (the value would live in two places).
4. **Prompts.**
   - **Chosen: one TOML file per version** with `system`, `passage` and `user` templates (`str.format`), so every
     rendering choice, including how one passage looks, is part of the version. A unit test pins the SHA-256 of what every
     released version renders for a fixed sample, so the code that assembles the messages is pinned too. Versions
     are listed from the folder.
   - Rejected: two `.txt` files per version (the passage format would fall back into code). Jinja (a dependency for
     two substitutions). A prompt hash column on `runs` (the stored messages are a stronger record).
5. **Stored prompt.**
   - **Chosen: the messages list exactly as passed to `llm.chat`, as JSONB.**
   - Rejected: one joined string (a format that was never sent). Neither form is the token sequence after Ollama's
     chat template; the template is fixed by the stored model name.
6. **Context overflow.**
   - **Chosen: record counts only; one rule, `context_overflow(timings, num_ctx)`**, true when
     `prompt_eval_count + eval_count >= num_ctx - 1`: the prompt was cut (Ollama reports `num_ctx - 1`), or prompt +
     answer ran past the window (Ollama drops the start mid-answer, measured with `llama3.2` at `num_ctx` 256: 229 +
     505 tokens, `done_reason` still `"stop"`). `generate` logs a warning. Not a failure category.
   - Rejected: failing the question (the generate stage could never finish, and a config with a too-small `num_ctx`
     would hide its worst questions). A stored boolean (duplicate of the counts). Counting tokens before sending (no
     tokenizer in the chat API).
7. **Timings.**
   - **Chosen: each `Timings` stored whole as JSONB (`embed_timings`, `gen_timings`) plus a `search_ms` float.**
     A `TimingsJSON` column type does `asdict()` on write and `Timings(**json)` on read, so the columns are typed
     `Timings`. Tokens/s stays derived (B5).
   - Rejected: about ten flat columns (mapping code both ways, and a new `Timings` field silently not stored).
8. **Warm-up.**
   - **Chosen: one `warm_up(client, config)` that warms both models**, called by the callers (B4 before each timed
     stage, the CLI before `answer`). Stage functions never warm up. `warm_up` and `generate` read the same
     `config.num_ctx`.
   - Rejected: warm-up inside the stage functions (hidden first-call state). Leaving it all to B4 (B4 would have to
     know the `num_ctx` trap).
9. **Manual check.**
   - **Chosen: `task ask`**, a CLI in `pipeline.py` that answers one question ID with a given config, refuses a model
     that isn't fully embedded, prints the result, and writes nothing to the DB.

## 5. Decided design

### 5.1 Layout (new/changed)

```
backend/
  migrations/versions/<rev>_runs.py           # runs + run_results, down_revision = "782387c5eb28"
  src/rag_eval/
    models.py                                 # + Run, RunResult
    pipeline.py                               # config, stages, prompts, warm-up, overflow rule, CLI
    prompts/rag/v1.toml
  tests/
    unit/test_generate.py                     # config, render, generate, warm-up, overflow rule
    unit/test_prompts.py                      # pinned hashes, every released version renders
    integration/test_pipeline.py              # retrieve, passage_texts, answer, tables
Taskfile.yml                                  # + ask
CLAUDE.md                                     # RAG pipeline section: the three-function interface below
```

- **CLAUDE.md**: the "RAG pipeline" section's `answer(question, config) -> (answer, retrieved_chunks, timings)` line
  is replaced by the `retrieve` / `generate` / `answer` signatures of §5.4, with one sentence on why (B4 runs stage by
  stage).

### 5.2 Tables and migration

| Table | Columns |
|---|---|
| `runs` | `id serial PK`, `subset_id int not null FK → subsets`, `embedding_model text not null`, `k int not null`, `generator text not null`, `prompt_version text not null`, `num_ctx int not null`, `temperature float8 not null`, `created_at timestamptz not null default now()` |
| `run_results` | `run_id int not null FK → runs`, `question_id bigint not null FK → questions`, PK `(run_id, question_id)`; `passage_ids bigint[] not null`, `scores float8[] not null`, `embed_timings jsonb not null`, `search_ms float8 not null`; `messages jsonb`, `answer text`, `gen_timings jsonb` (null until the generate stage) |

- **Check constraints** on `run_results`, declared in the model's `__table_args__` and in the migration:
  - `cardinality(passage_ids) = cardinality(scores)`;
  - `(answer IS NULL) = (messages IS NULL) AND (answer IS NULL) = (gen_timings IS NULL)`: the generate stage writes
    all three in one update, so "answer is not null" means generation is complete.
- **Models** (`models.py`): `Run` and `RunResult`, using `ARRAY(BigInteger)`, `ARRAY(Double)`, `JSONB`
  (`sqlalchemy.dialects.postgresql`). Python types: `passage_ids: list[int]`, `scores: list[float]`,
  `embed_timings: dict[str, Any]`, `messages: list[dict[str, str]] | None`, `gen_timings: dict[str, Any] | None`.
  `messages` and `gen_timings` use `JSONB(none_as_null=True)`: otherwise SQLAlchemy stores Python `None` as JSON
  `null`, not SQL NULL, and a retrieval-only row would fail the all-or-none check.
- **No unique constraint on runs' config**: running the same config twice is legitimate.
- **No `ON DELETE CASCADE`, no extra indexes**: nothing deletes runs yet; the PK serves "rows of run R".
- **Status and progress** are not on `runs`: they belong to B4's job row.
- **Resume queries the shape supports** (B4 writes them; B3's integration test shows they work):
  - retrieve stage: subset questions, in `position` order, with no `run_results` row for the run;
  - generate stage: `run_results` rows of the run with `answer IS NULL`, in subset `position` order.
- **Compatibility**: `test_migrations.py` must pass unchanged (`alembic check`, `downgrade base`).

### 5.3 `rag_eval/prompts/rag/v1.toml`

Three keys, all required: `system`, `passage`, `user`.

```toml
system = """You are a biomedical expert. Answer the question using only the passages provided.
If the passages do not contain the answer, say that they don't.
Answer in one to three sentences. For a yes/no question, start with "Yes" or "No"."""

passage = "[{rank}] {text}"

user = """Passages:

{passages}

Question: {question}"""
```

- Placeholders: `{rank}` and `{text}` in `passage`; `{passages}` and `{question}` in `user`. `system` has none and is
  sent unchanged, identical for every question.
- The wording above is the proposed v1; the builder may tune it until the branch merges. Its hash is pinned at merge,
  and from then on it's frozen.

### 5.4 `rag_eval/pipeline.py`

```python
PROMPTS_DIR = Path(__file__).parent / "prompts" / "rag"

@dataclass(frozen=True)
class RunConfig:
    embedding_model: str        # canonical after __post_init__
    k: int
    generator: str              # canonical after __post_init__
    prompt_version: str
    num_ctx: int
    temperature: float = 0.0

@dataclass(frozen=True)
class Retrieval:
    hits: list[Hit]             # rank order, from embeddings.search
    texts: list[str]            # texts[i] is the text of hits[i]
    embed_timings: llm.Timings
    search_ms: float

@dataclass(frozen=True)
class Generation:
    messages: list[dict[str, str]]   # exactly what llm.chat was given
    answer: str
    timings: llm.Timings

def prompt_versions() -> list[str]
def render(version: str, question: str, passages: list[str]) -> list[dict[str, str]]
def passage_texts(session, ids: list[int]) -> list[str]
def retrieve(session, client, config: RunConfig, question: str) -> Retrieval
def generate(client, config: RunConfig, question: str, passages: list[str]) -> Generation
def answer(session, client, config: RunConfig, question: str) -> tuple[Retrieval, Generation]
def warm_up(client, config: RunConfig) -> None
def context_overflow(t: llm.Timings, num_ctx: int) -> bool
def main() -> None
```

- **`RunConfig.__post_init__`** sets `embedding_model` and `generator` to `llm.canonical(...)` (via
  `object.__setattr__`, the dataclass is frozen). No other validation: the CLI (argparse `int`) and later the API are
  the trust boundaries; `render` checks the version.
- **`prompt_versions()`**: stems of `PROMPTS_DIR/*.toml`, sorted by the number after `v` (`v2` before `v10`).
- **`render(version, question, passages)`**:
  - raises `ValueError` if `version not in prompt_versions()` (also keeps a version string from becoming a path);
  - loads the TOML with `tomllib` (no cache: one small file per call is negligible);
  - returns `[{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"].format(question=…,
    passages="\n\n".join(p["passage"].format(rank=i, text=t) for i, t in enumerate(passages, 1)))}]`.
  - Braces in the question or passage text are safe: inserted values are never parsed again.
- **`passage_texts(session, ids)`**: one `SELECT id, text FROM passages WHERE id = ANY(:ids)`, returned in the order of
  `ids`; raises `KeyError` on an ID with no passage. B4's generate stage uses it to reload texts from
  `run_results.passage_ids`.
- **`retrieve`**:
  1. `vector, embed_timings = embeddings.embed_query(client, config.embedding_model, question)`;
  2. `search_ms` = `time.perf_counter()` around `embeddings.search(session, config.embedding_model, vector, config.k)`
     only (not the text fetch);
  3. raises `ValueError` if fewer than `k` hits came back (the model has no or too few embeddings; with the full corpus
     this never happens);
  4. `texts = passage_texts(session, [h.passage_id for h in hits])`.
- **`generate`**:
  1. `messages = render(config.prompt_version, question, passages)`;
  2. `text, timings = llm.chat(client, config.generator, messages, num_ctx=config.num_ctx,
     temperature=config.temperature)`;
  3. if `context_overflow(timings, config.num_ctx)`: `log.warning(...)` with the counts and `num_ctx`;
  4. returns `Generation(messages, text, timings)`.
- **`answer`**: `r = retrieve(...)`, `g = generate(client, config, question, r.texts)`, returns `(r, g)`. No warm-up.
- **`warm_up`**: `llm.warm_up_embedding(client, config.embedding_model)`, then
  `llm.warm_up_chat(client, config.generator, config.num_ctx)`.
- **`context_overflow`**: `(t.prompt_eval_count or 0) + (t.eval_count or 0) >= num_ctx - 1`. The single definition
  B5 and the UI use; nobody copies the threshold.
- **Storing results (for B4, not called in B3 code)**: `embed_timings=r.embed_timings`,
  `gen_timings=g.timings`, `messages=g.messages`, `passage_ids=[h.passage_id for h in r.hits]`,
  `scores=[h.score for h in r.hits]`. Reading back: `row.gen_timings` is a `llm.Timings`.
- **Errors**: Ollama and DB errors propagate. No retries.
- **CLI** `python -m rag_eval.pipeline QUESTION_ID --embed M --k N --gen M --prompt V [--num-ctx 4096]`:
  1. argparse checks `--prompt` against `prompt_versions()` (`choices`) and `--k`/`--num-ctx` >= 1, before any DB
     or model call; `logging.basicConfig(level=INFO)`, `Session(engine)`, `client = llm.connect()`, build `RunConfig`;
  2. load the `Question` (exit with a message if missing);
  3. **embedding guard**: `embeddings.missing_count(session, config.embedding_model)` (passages with no row for the
     model, the same query `embed_corpus` counts with; B4's ensure-embeddings stage reuses it); if not 0, exit
     non-zero with `"{model}: {missing} passages not embedded; run task data:embed MODEL=…"`;
  4. `warm_up`, then `answer`;
  5. print: question ID and text; reference answer; each hit as `rank  passage_id  score  ✓` (✓ when the ID is in
     `relevant_passage_ids`); relevant IDs not retrieved; the answer; one timings line (embed wall ms, search ms,
     generation wall ms, prompt tokens and ms, eval tokens and ms, load ms); a `⚠ context overflow` line when the rule
     fires.
  6. Writes nothing to the DB. Doesn't print the messages or tokens/s.

### 5.5 Taskfile

| Task | Does |
|---|---|
| `ask Q=… EMBED=… K=… GEN=… PROMPT=… [NUM_CTX=…]` | `requires: vars: [Q, EMBED, K, GEN, PROMPT]`, then `db:up`, and in `backend`: `uv run python -m rag_eval.pipeline {{.Q}} --embed {{.EMBED}} --k {{.K}} --gen {{.GEN}} --prompt {{.PROMPT}}`, adding `--num-ctx {{.NUM_CTX}}` only when set (argparse default 4096, the CLAUDE.md value) |

- No model names in the Taskfile. No new dependencies (`tomllib` is stdlib), no new `.env` keys.

## 6. Test plan

**Unit** (`tests/unit`, no DB, no Ollama, `FakeOllama`):
- `test_generate.py`:
  - `RunConfig("bge-m3", 5, "qwen3.5:4b", "v1", 4096)` stores `bge-m3:latest` and `qwen3.5:4b`; temperature 0.0.
  - `render("v1", …)`: two messages, system then user; the system content equals the file's `system` and is identical
    for two different questions; passages appear in the given order as `[1] …`, `[2] …`; the question appears after
    them; a question and a passage containing `{x}` and `}` render unchanged.
  - `render("v999", …)` and `render("../x", …)` raise `ValueError`.
  - `prompt_versions()` sorts numerically: with `PROMPTS_DIR` monkeypatched to a tmp dir holding `v1`, `v10`, `v2`,
    it returns `["v1", "v2", "v10"]`.
  - `generate`: one `chat` call with `model=config.generator`, `messages == render(...)`, options from the config;
    returns the fake's reply, the same messages, and Timings with `prompt_eval_count` = words of the messages.
  - **Overflow**: `context_overflow` table at `num_ctx` 4096, (prompt, answer) tokens — `(None, None) → False`,
    `(4094, 0) → False`, `(4095, 0) → True`, `(4095, None) → True`, `(4000, 50) → False`, `(4000, 200) → True`.
    `generate` with `num_ctx` below the fake's word count logs a warning (`caplog`); with a large `num_ctx` it
    doesn't.
  - **Warm-up**: `warm_up` then `generate` on one fake: calls are embed with `input=[]` for the embedding model, chat
    with `messages=[]` for the generator, then the timed chat; the warm-up chat's `num_ctx` equals the timed chat's.
- `test_prompts.py`:
  - `RELEASED = {"v1": "<sha256>"}`: the SHA-256 of `json.dumps(render(v, *SAMPLE), sort_keys=True)` for a fixed
    sample (2 passages, braces); asserts `{v: rendered_sha(v) for v in prompt_versions()} == RELEASED`. One assertion
    catches an edited, deleted or unpinned version, and a change in `render` itself (separator, rank numbering,
    roles), which a hash of the file would miss.
  - Every released version has exactly the keys `system`, `passage`, `user` and renders with sample data.

**Integration** (`tests/integration`, `rag_eval_test` + fixture, `FakeOllama`):
- `test_pipeline.py` (fixture embedded with `embed_corpus(session, FakeOllama(), "bge-m3")` in the test):
  - **Retrieval order**: `retrieve` for question 2565 with k=5 returns the same hits, in the same order, as
    `embeddings.search` for that query; rank 1 is its relevant passage; `texts` equal the passages' texts in rank order;
    `embed_timings` come from the fake; `search_ms >= 0`.
  - `retrieve` with a model that has no embeddings raises `ValueError`.
  - `passage_texts` returns texts in the order of the IDs given (not ID order) and raises `KeyError` on an unknown ID.
  - `answer` end to end: the user message's first passage is the rank-1 text; the answer is the fake's reply.
  - **Tables**: insert a `Run` (fixture subset) and a `RunResult` from `answer`'s output with only retrieval fields,
    then complete it with the generation fields; reload and check `gen_timings` equals the original `Timings` and
    `messages` round-trips.
  - **Constraints**: arrays of different lengths are rejected; an `answer` without `gen_timings` is rejected.
  - **Resume shape**: with two subset questions retrieved and one generated, the two resume queries of §5.2 return
    the remaining subset questions and the one row with no answer.
- `test_migrations.py`: unchanged; passes with the new revision.

**Manual** (real Ollama, by hand): §7.

## 7. Acceptance

- `task check` and `task test` green. No test reaches the real Ollama.
- `task db:migrate` applies the new revision on the dev DB; `test_migrations.py` passes unchanged.
- **Precondition**: one embedding model fully embedded in the dev DB (`task data:embed MODEL=bge-m3`, about 3 h on
  the CPU).
- `task ask Q=<a dev-20 question> EMBED=bge-m3 K=5 GEN=qwen3.5:4b PROMPT=v1` prints the retrieved passages with ✓
  on relevant ones, an answer, and timings with a small `load_ms` (the warm-up worked), and no overflow warning.
- `task ask` with a model that isn't fully embedded exits non-zero with the guard message.

## 8. Calls made (correct if wrong)

- **Retrieval order is tested at the integration tier**, not the unit tier: `search` is SQL. The unit tier covers
  rendering order, the generate path and timings. (The roadmap's "unit tests … cover retrieval order" is met this way.)
- **`retrieve` raises on fewer than k hits.** It catches a model with no embeddings everywhere; the CLI's full-count
  guard covers a partly embedded corpus; B4's ensure-embeddings stage covers runs.
- **`search_ms` times `search` only**, not the k-row text fetch (a PK lookup, negligible).
- **The question is passed as text**, not a `Question` row: the pipeline knows nothing about the dataset.
- **Prompt loading lives in `pipeline.py`.** B6 may move it to a shared module when judge prompts arrive.
- **Passages are labelled `[1]…[k]` by rank**, not by PubMed ID.
- **Two check constraints** on `run_results` (array lengths, generation fields all-or-none), with
  `JSONB(none_as_null=True)` on the nullable JSONB columns so the second one sees SQL NULL.
- **CLAUDE.md's interface line is updated in this branch** to the three functions.
- **Not stored**: the Ollama model digest (re-pulling a tag changes the model under the same name; same rule as B2:
  don't re-pull mid-comparison). `num_predict` is not set (Ollama's default, unbounded); it joins the config only if
  answers start to ramble.
- **No unique constraint, no cascade, no extra index** on the new tables.
- **`alembic check` on `ARRAY(Double)` and `JSONB`**: expected to pass. If it reports a false type diff, fix it in
  `migrations/env.py`, not by changing the column types.

## 9. Left to the builder

- The final v1 wording, within §5.3's placeholders and intent, until it's pinned at merge.
- Exact print, log and error message formats of the CLI and of the overflow warning.
- Migration revision ID and file name; test function names; whether `Retrieval`/`Generation` are dataclasses or
  `NamedTuple`s.
- How the integration tests share the per-test fixture embedding (a function-scoped pytest fixture is enough: the
  fake embeds 223 passages in milliseconds, and a wider scope would leak embeddings past the savepoint rollback).
