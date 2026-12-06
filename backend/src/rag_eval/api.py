from fastapi import FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from rag_eval.db import engine

app = FastAPI()


@app.get("/api/health")
def health() -> JSONResponse:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        # The driver message, without SQLAlchemy's SQL dump and doc link.
        db = str(getattr(exc, "orig", None) or exc)
        return JSONResponse({"status": "error", "db": db}, status_code=503)
    return JSONResponse({"status": "ok", "db": "ok"})
