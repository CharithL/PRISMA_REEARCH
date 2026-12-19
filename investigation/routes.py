from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from .analysis import pool
from .director import report, run

router = APIRouter(prefix="/investigation")


@router.post("")
def investigate(
    question: str = Query(min_length=1, max_length=1000),
    rounds: int = Query(2, ge=1, le=8),
    width: int = Query(3, ge=1, le=10),
    web: bool = False,
):
    if not question.strip():
        raise HTTPException(422, "Provide a question")
    state = run(question, rounds, width, web=web)
    return {"state": state, "report": report(state)}


class Estimate(BaseModel):
    study: str
    effect: float
    se: float


@router.post("/pool")
def analyze(rows: list[Estimate]):
    try:
        return pool([r.model_dump() for r in rows])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
