"""Scoring passes: write one from a stored run, summarize it, print it.

Reads `runs` and `run_results`, never writes them.
"""

import argparse
import sys
from dataclasses import dataclass
from statistics import fmean

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rag_eval import jobs, metrics, pipeline
from rag_eval.models import Question, Run, RunResult, Score, ScoringPass, Subset, SubsetQuestion


class IncompleteRun(Exception):
    """The run still has questions to retrieve or answer: score_run refuses it."""


@dataclass(frozen=True)
class MetricSummary:
    metric: str  # "recall@5"
    mean: float | None  # over non-null values; None if none
    scored: int  # rows with a value
    unscored: int  # rows with value NULL (B6)
    ceiling: float | None  # precision@c / recall@c: mean ceiling over the scored questions; else None


@dataclass(frozen=True)
class PassSummary:
    scored: int  # questions with at least one valued row
    metrics: list[MetricSummary]  # retrieval names in `retrieval_names` order, then others alphabetically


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
        raise IncompleteRun(f"run {run.id} is not complete: {n} questions not retrieved")
    if n := len(jobs.to_generate(session, run)):
        raise IncompleteRun(f"run {run.id} is not complete: {n} questions not answered")
    scoring_pass = ScoringPass(run_id=run.id)
    session.add(scoring_pass)
    session.flush()
    loaded = session.execute(
        select(RunResult.question_id, RunResult.passage_ids, Question.relevant_passage_ids)
        .join(Question, Question.id == RunResult.question_id)
        .where(RunResult.run_id == run.id)
    )
    for question_id, ranked, relevant in loaded:
        try:
            scores = metrics.retrieval_scores(ranked, relevant, run.k)
        except ValueError as e:  # a metric guard: the stored data is broken; say where
            e.add_note(f"run {run.id}, question {question_id}")
            raise
        session.add_all(
            Score(scoring_pass_id=scoring_pass.id, question_id=question_id, metric=name, value=value)
            for name, value in scores.items()
        )
    session.flush()
    return scoring_pass


def pass_summary(session: Session, pass_id: int) -> PassSummary:
    """One summary per metric of the pass, and how many questions it scored."""
    k = session.scalars(select(Run.k).join(ScoringPass, ScoringPass.run_id == Run.id).where(ScoringPass.id == pass_id))
    known = metrics.retrieval_names(k.one())
    grouped: dict[str, list[tuple[float | None, int]]] = {}
    scored: set[int] = set()
    for question_id, metric, value, n_relevant in session.execute(
        select(Score.question_id, Score.metric, Score.value, func.cardinality(Question.relevant_passage_ids))
        .join(Question, Question.id == Score.question_id)
        .where(Score.scoring_pass_id == pass_id)
    ):
        grouped.setdefault(metric, []).append((value, n_relevant))
        if value is not None:
            scored.add(question_id)
    out = []
    for metric in [n for n in known if n in grouped] + sorted(grouped.keys() - known.keys()):
        valued = [(v, n) for v, n in grouped[metric] if v is not None]
        prefix, c = known.get(metric, ("", 0))  # "" has no ceiling: names outside `known` get ceiling None
        bound = metrics.CEILINGS.get(prefix)
        out.append(
            MetricSummary(
                metric=metric,
                mean=fmean(v for v, _ in valued) if valued else None,
                scored=len(valued),
                unscored=len(grouped[metric]) - len(valued),
                ceiling=fmean(bound(n, c) for _, n in valued) if bound and valued else None,
            )
        )
    return PassSummary(scored=len(scored), metrics=out)


def run_summary(session: Session, run: Run) -> RunSummary:
    """Latency, throughput and overflow from `run_results`. Works on an incomplete run: `answered` says how far."""
    questions = session.execute(
        select(func.count()).select_from(SubsetQuestion).where(SubsetQuestion.subset_id == run.subset_id)
    ).scalar_one()
    # Timing columns only: `messages` holds every full prompt.
    results = session.execute(
        select(RunResult.embed_timings, RunResult.search_ms, RunResult.gen_timings).where(RunResult.run_id == run.id)
    ).all()
    generated = [(e, s, g) for e, s, g in results if g is not None]
    components: dict[str, list[float | None]] = {
        "embed": [e.wall_ms for e, _, _ in results],
        "search": [s for _, s, _ in results],
        "generate": [g.wall_ms for _, _, g in generated],
        "prompt_eval": [g.prompt_eval_ms for _, _, g in generated],
        "eval": [g.eval_ms for _, _, g in generated],
        "total": [e.wall_ms + s + g.wall_ms for e, s, g in generated],
    }
    latency = {}
    for name, raw in components.items():
        values = [v for v in raw if v is not None]
        latency[name] = Percentiles(metrics.percentile(values, 0.5), metrics.percentile(values, 0.95), len(values))
    return RunSummary(
        questions=questions,
        answered=len(generated),
        overflow=sum(pipeline.context_overflow(g, run.num_ctx) for _, _, g in generated),
        latency=latency,
        tokens_per_s=metrics.tokens_per_s(g for _, _, g in generated),
    )


def _f(x: float | None, fmt: str) -> str:
    return "-" if x is None else format(x, fmt)


def report(session: Session, scoring_pass: ScoringPass) -> str:
    """The text `task rescore` prints: run config, pass counts, retrieval table with ceilings, latency, tokens/s."""
    run = session.get_one(Run, scoring_pass.run_id)
    subset = session.get_one(Subset, run.subset_id).name
    ps = pass_summary(session, scoring_pass.id)
    rs = run_summary(session, run)
    out = [
        f"run {run.id}  {subset}  {run.embedding_model}  k={run.k}  {run.generator}  "
        f"prompt {run.prompt_version}  ctx {run.num_ctx}  temp {run.temperature:g}",
        f"pass {scoring_pass.id}  scored {ps.scored}/{rs.questions} questions  answered {rs.answered}  "
        f"overflow {rs.overflow}",
        "",
    ]
    # score_run writes every retrieval name of run.k, so each lookup below exists.
    known = metrics.retrieval_names(run.k)
    by_name = {m.metric: m for m in ps.metrics}
    out.append(f"{'retrieval':<12}" + "".join(f"{f'@{c}':>7}" for c in metrics.cutoffs(run.k)))
    for prefix in metrics.RETRIEVAL:
        row = [by_name[name] for name, (m, _) in known.items() if m == prefix]
        out.append(f"{prefix:<12}" + "".join(f"{_f(s.mean, '.2f'):>7}" for s in row))
        if prefix in metrics.CEILINGS:
            out.append(f"{'  max':<12}" + "".join(f"{_f(s.ceiling, '.2f'):>7}" for s in row))
    out += [f"{m.metric:<12}{_f(m.mean, '.2f'):>7}" for m in ps.metrics if m.metric not in known]
    out += ["", f"{'latency ms':<14}{'p50':>8}{'p95':>8}"]
    labels = {"prompt_eval": "  prompt eval", "eval": "  eval"}
    for name, p in rs.latency.items():
        out.append(f"{labels.get(name, name):<14}{_f(p.p50, '.0f'):>8}{_f(p.p95, '.0f'):>8}")
    out.append(f"{'tokens/s':<14}{_f(rs.tokens_per_s, '.1f'):>8}   (Σ eval tokens / Σ eval time)")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m rag_eval.scoring", description="Score a finished run and print its metrics"
    )
    parser.add_argument("run", type=pipeline.positive, help="run ID")
    args = parser.parse_args()

    from rag_eval.db import engine

    try:
        # The get goes inside begin(): a get first would autobegin, and begin() would then raise.
        with Session(engine) as session, session.begin():
            run = session.get(Run, args.run)
            if run is None:
                sys.exit(f"run {args.run} not found")
            print(report(session, score_run(session, run)))
    except IncompleteRun as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
