from fastapi import FastAPI, Response
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from rag_eval.db import engine

app = FastAPI()


class Health(BaseModel):
    db: str  # "ok", or the driver error message


@app.get("/api/health", responses={503: {"model": Health}})
def health(response: Response) -> Health:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        response.status_code = 503
        # The driver message, without SQLAlchemy's SQL dump and doc link.
        return Health(db=str(getattr(exc, "orig", None) or exc))
    return Health(db="ok")
