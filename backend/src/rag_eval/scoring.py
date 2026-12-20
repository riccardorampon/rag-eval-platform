"""Scoring passes: write one from a stored run, summarize it, print it.

Reads `runs` and `run_results`, never writes them.
"""

from dataclasses import dataclass
from statistics import fmean

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rag_eval import jobs, metrics, pipeline
from rag_eval.models import Question, Run, RunResult, Score, ScoringPass, SubsetQuestion

RETRIEVAL = ("hit", "mrr", "precision", "recall")  # order of metrics.retrieval_scores
CEILINGS = {"precision": metrics.precision_max, "recall": metrics.recall_max}


@dataclass(frozen=True)
class MetricSummary:
    metric: str  # "recall@5"
    mean: float | None  # over non-null values; None if none
    scored: int  # rows with a value
    unscored: int  # rows with value NULL (B6)
    max: float | None  # precision@c / recall@c: mean ceiling over the scored questions; else None


@dataclass(frozen=True)
class Percentiles:
    p50: float | None
    p95: float | None
    n: int  # questions that had this timing


@dataclass(frozen=True)
class RunSummary:
    questions: int  # subset size
    answered: int  # rows with an answer
    overflow: int  # rows where pipeline.context_overflow(gen_timings, run.num_ctx)
    latency: dict[str, Percentiles]  # ms; keys in order: embed, search, generate, prompt_eval, eval, total
    tokens_per_s: float | None


def score_run(session: Session, run: Run) -> ScoringPass:
    """Add a pass with every retrieval score of a complete run. The caller owns the transaction."""
    if n := len(jobs.to_retrieve(session, run)):
        raise ValueError(f"run {run.id} is not complete: {n} questions not retrieved")
    if n := len(jobs.to_generate(session, run)):
        raise ValueError(f"run {run.id} is not complete: {n} questions not answered")
    scoring_pass = ScoringPass(run_id=run.id)
    session.add(scoring_pass)
    session.flush()
    loaded = session.execute(
        select(RunResult.question_id, RunResult.passage_ids, Question.relevant_passage_ids)
        .join(Question, Question.id == RunResult.question_id)
        .where(RunResult.run_id == run.id)
    )
    session.add_all(
        Score(scoring_pass_id=scoring_pass.id, question_id=question_id, metric=name, value=value)
        for question_id, ranked, relevant in loaded
        for name, value in metrics.retrieval_scores(ranked, relevant, run.k).items()
    )
    session.flush()
    return scoring_pass


def _cutoff(metric: str) -> tuple[str, int] | None:
    """`("recall", 5)` for B5's `recall@5`; None for any other name (B6's judge metrics)."""
    prefix, _, cutoff = metric.partition("@")
    return (prefix, int(cutoff)) if prefix in RETRIEVAL and cutoff.isdigit() else None


def _order(metric: str) -> tuple[int, int, int, str]:
    parsed = _cutoff(metric)
    return (0, RETRIEVAL.index(parsed[0]), parsed[1], "") if parsed else (1, 0, 0, metric)


def pass_summary(session: Session, pass_id: int) -> list[MetricSummary]:
    """One summary per metric of the pass: B5's names in `retrieval_scores` order, then others alphabetically."""
    grouped: dict[str, list[tuple[float | None, int]]] = {}
    for metric, value, n_relevant in session.execute(
        select(Score.metric, Score.value, func.cardinality(Question.relevant_passage_ids))
        .join(Question, Question.id == Score.question_id)
        .where(Score.scoring_pass_id == pass_id)
    ):
        grouped.setdefault(metric, []).append((value, n_relevant))
    out = []
    for metric in sorted(grouped, key=_order):
        valued = [(v, n) for v, n in grouped[metric] if v is not None]
        parsed = _cutoff(metric)
        ceiling = CEILINGS.get(parsed[0]) if parsed else None
        out.append(
            MetricSummary(
                metric=metric,
                mean=fmean(v for v, _ in valued) if valued else None,
                scored=len(valued),
                unscored=len(grouped[metric]) - len(valued),
                max=fmean(ceiling(n, parsed[1]) for _, n in valued) if ceiling and parsed and valued else None,
            )
        )
    return out


def run_summary(session: Session, run: Run) -> RunSummary:
    """Latency, throughput and overflow from `run_results`. Works on an incomplete run: `answered` says how far."""
    questions = session.scalar(select(func.count()).where(SubsetQuestion.subset_id == run.subset_id)) or 0
    results = list(session.scalars(select(RunResult).where(RunResult.run_id == run.id)))
    generated = [(r, r.gen_timings) for r in results if r.gen_timings is not None]
    components: dict[str, list[float | None]] = {
        "embed": [r.embed_timings.wall_ms for r in results],
        "search": [r.search_ms for r in results],
        "generate": [g.wall_ms for _, g in generated],
        "prompt_eval": [g.prompt_eval_ms for _, g in generated],
        "eval": [g.eval_ms for _, g in generated],
        "total": [r.embed_timings.wall_ms + r.search_ms + g.wall_ms for r, g in generated],
    }
    latency = {}
    for name, raw in components.items():
        values = [v for v in raw if v is not None]
        latency[name] = Percentiles(metrics.percentile(values, 0.5), metrics.percentile(values, 0.95), len(values))
    return RunSummary(
        questions=questions,
        answered=len(generated),
        overflow=sum(pipeline.context_overflow(g, run.num_ctx) for _, g in generated),
        latency=latency,
        tokens_per_s=metrics.tokens_per_s(g for _, g in generated),
    )
