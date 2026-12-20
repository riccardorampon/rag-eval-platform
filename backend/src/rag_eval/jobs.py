"""Jobs: enqueue a run, claim it, run its stages with per-item commits, requeue a failure. Process: rag_eval.worker."""

import argparse
import logging
import sys
import threading
import traceback
from dataclasses import asdict, fields

from sqlalchemy import exists, func, select
from sqlalchemy.orm import Session

from rag_eval import embeddings, llm, pipeline
from rag_eval.models import Job, Passage, Question, Run, RunResult, Subset, SubsetQuestion
from rag_eval.pipeline import RunConfig

log = logging.getLogger(__name__)
LOG_EVERY = 10  # questions, during retrieve and generate


class Stopped(Exception):
    """The stop event was set: raised by run_job after the current item is committed."""


def config_of(run: Run) -> RunConfig:
    return RunConfig(**{f.name: getattr(run, f.name) for f in fields(RunConfig)})


def to_retrieve(session: Session, run: Run) -> list[int]:
    """Subset questions with no `run_results` row for `run`, in subset position order."""
    return list(
        session.scalars(
            select(SubsetQuestion.question_id)
            .where(
                SubsetQuestion.subset_id == run.subset_id,
                ~exists().where(RunResult.run_id == run.id, RunResult.question_id == SubsetQuestion.question_id),
            )
            .order_by(SubsetQuestion.position)
        )
    )


def to_generate(session: Session, run: Run) -> list[RunResult]:
    """The run's rows with no answer yet, in subset position order."""
    return list(
        session.scalars(
            select(RunResult)
            .join(
                SubsetQuestion,
                (SubsetQuestion.subset_id == run.subset_id) & (SubsetQuestion.question_id == RunResult.question_id),
            )
            .where(RunResult.run_id == run.id, RunResult.answer.is_(None))
            .order_by(SubsetQuestion.position)
        )
    )


def enqueue_run(session: Session, client: llm.Client, subset: str, config: RunConfig) -> Job:
    """Check everything, then add a run and its queued job. The caller owns the transaction."""
    subset_id = session.scalar(select(Subset.id).where(Subset.name == subset))
    if subset_id is None:
        raise ValueError(f"no subset named {subset!r}")
    if config.prompt_version not in pipeline.prompt_versions():
        raise ValueError(f"unknown prompt version {config.prompt_version!r}")
    if config.k < 1:
        raise ValueError(f"k must be >= 1, got {config.k}")
    if config.num_ctx < 1:
        raise ValueError(f"num_ctx must be >= 1, got {config.num_ctx}")
    for model, role, message in (
        (config.embedding_model, "embedding", "is not an embedding model"),
        (config.generator, "completion", "is not a generator (chat) model"),
    ):
        caps = llm.capabilities(client, model)
        if caps is None:
            raise ValueError(f"{model} is not pulled; run ollama pull {model}")
        if role not in caps:
            raise ValueError(f"{model} {message}")
    run = Run(subset_id=subset_id, **asdict(config))
    job = Job(kind="run", run=run)
    session.add(job)
    session.flush()
    return job


def claim(session: Session) -> Job | None:
    """The next job, orphaned `running` ones first (the worker lock makes every `running` job an orphan)."""
    job = session.scalar(
        select(Job)
        .where(Job.status.in_(("running", "queued")))
        .order_by((Job.status == "running").desc(), Job.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if job is None:
        return None
    job.status = "running"
    job.started_at = func.coalesce(Job.started_at, func.now())  # pyright: ignore[reportAttributeAccessIssue]
    session.commit()
    return job


def requeue(session: Session, job_id: int) -> Job:
    job = session.get(Job, job_id)
    if job is None:
        raise ValueError(f"job {job_id} not found")
    if job.status != "failed":
        raise ValueError(f"job {job_id} is {job.status}, only failed jobs can be retried")
    job.status, job.error, job.finished_at = "queued", None, None
    session.commit()
    return job


def _questions(session: Session, run: Run) -> dict[int, str]:
    rows = session.execute(
        select(Question.id, Question.question)
        .join(SubsetQuestion, SubsetQuestion.question_id == Question.id)
        .where(SubsetQuestion.subset_id == run.subset_id)
    )
    return {qid: text for qid, text in rows}


def run_job(session: Session, client: llm.Client, job: Job, stop: threading.Event) -> None:
    """Embed, retrieve, generate. What's left is derived from the data; every item is committed as it's made."""
    run = job.run
    config = config_of(run)

    def step(stage: str, done: int, total: int) -> None:
        job.stage, job.done, job.total = stage, done, total
        session.commit()

    def check_stop() -> None:
        if stop.is_set():
            raise Stopped

    def progress() -> None:
        if job.done % LOG_EVERY == 0:
            log.info("job %d: %s %d/%d", job.id, job.stage, job.done, job.total)

    # embed
    total = session.scalar(select(func.count()).select_from(Passage)) or 0
    already = total - embeddings.missing_count(session, config.embedding_model)
    step("embed", already, total)

    def on_batch(done: int) -> None:
        step("embed", already + done, total)
        check_stop()

    embeddings.embed_corpus(session, client, config.embedding_model, on_batch=on_batch)

    n = session.scalar(select(func.count()).where(SubsetQuestion.subset_id == run.subset_id)) or 0

    # retrieve
    ids = to_retrieve(session, run)
    step("retrieve", n - len(ids), n)
    log.info("job %d: retrieve, %d questions left", job.id, len(ids))
    if ids:
        questions = _questions(session, run)
        pipeline.warm_up(client, config)
        for qid in ids:
            r = pipeline.retrieve(session, client, config, questions[qid])
            session.add(
                RunResult(
                    run_id=run.id,
                    question_id=qid,
                    passage_ids=[h.passage_id for h in r.hits],
                    scores=[h.score for h in r.hits],
                    embed_timings=r.embed_timings,
                    search_ms=r.search_ms,
                )
            )
            job.done += 1
            session.commit()
            progress()
            check_stop()

    # generate
    rows = to_generate(session, run)
    step("generate", n - len(rows), n)
    log.info("job %d: generate, %d questions left", job.id, len(rows))
    if rows:
        questions = _questions(session, run)
        pipeline.warm_up(client, config)
        for row in rows:
            g = pipeline.generate(
                client, config, questions[row.question_id], pipeline.passage_texts(session, row.passage_ids)
            )
            row.messages, row.answer, row.gen_timings = g.messages, g.answer, g.timings
            job.done += 1
            session.commit()
            progress()
            check_stop()

    job.status = "done"
    job.finished_at = func.now()  # pyright: ignore[reportAttributeAccessIssue]
    session.commit()


def run_once(session: Session, client: llm.Client, stop: threading.Event) -> bool:
    """Claim one job and run it; False when there was nothing to claim. Ctrl-C and SystemExit pass through."""
    job = claim(session)
    if job is None:
        return False
    job_id, run_id = job.id, job.run_id
    log.info("job %d (run %d, %s): %s", job_id, run_id, job.kind, "resuming" if job.stage else "started")
    try:
        run_job(session, client, job, stop)
    except Stopped:
        session.rollback()
        job.status = "queued"
        session.commit()
        log.info("job %d (run %d): stopped at %s %d/%d, queued again", job_id, run_id, job.stage, job.done, job.total)
    except Exception:
        error = traceback.format_exc()
        session.rollback()
        job.status, job.error = "failed", error
        job.finished_at = func.now()  # pyright: ignore[reportAttributeAccessIssue]
        session.commit()
        log.error("job %d (run %d): failed at %s\n%s", job_id, run_id, job.stage, error)
    else:
        log.info("job %d (run %d): done", job_id, run_id)
    return True


def _list(session: Session) -> None:
    rows = session.execute(
        select(Job, Run, Subset.name)
        .join(Job.run)
        .join(Subset, Subset.id == Run.subset_id)
        .order_by(Job.id.desc())
        .limit(20)
    ).all()
    if not rows:
        print("no jobs")
    for job, run, subset in rows:
        line = (
            f"job {job.id:>4}  run {run.id:>4}  {job.status:<7}  {job.stage or '-':<8}  {job.done:>6}/{job.total:<6}"
            f"  {subset}  {run.embedding_model} k={run.k} {run.generator} {run.prompt_version} ctx={run.num_ctx}"
        )
        if job.status == "failed" and job.error:
            line += f"\n           {job.error.strip().splitlines()[-1]}"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rag_eval.jobs")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="queue a run")
    run.add_argument("--subset", required=True)
    run.add_argument("--embed", required=True, help="embedding model, e.g. bge-m3")
    run.add_argument("--k", required=True, type=pipeline.positive)
    run.add_argument("--gen", required=True, help="generator model, e.g. qwen3.5:4b")
    run.add_argument("--prompt", required=True, choices=pipeline.prompt_versions(), help="RAG prompt version")
    run.add_argument("--num-ctx", type=pipeline.positive, default=4096)
    sub.add_parser("list", help="the last 20 jobs")
    retry = sub.add_parser("retry", help="queue a failed job again")
    retry.add_argument("job", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from rag_eval.db import engine

    with Session(engine) as session:
        try:
            if args.cmd == "run":
                config = RunConfig(args.embed, args.k, args.gen, args.prompt, args.num_ctx)
                with session.begin():
                    job = enqueue_run(session, llm.connect(), args.subset, config)
                print(f"run {job.run_id} queued (job {job.id})")
            elif args.cmd == "list":
                _list(session)
            else:
                job = requeue(session, args.job)
                print(f"job {job.id} queued")
        except (ValueError, ConnectionError) as e:  # ConnectionError: Ollama is down
            sys.exit(str(e))


if __name__ == "__main__":
    main()
