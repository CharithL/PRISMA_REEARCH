"""Local single-user application. Run with python -m investigation.studio."""

import csv
import io
import json
import sqlite3
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event, Lock

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import intake
from .director import Archive, report, run
from .review import replicate
from .routes import Estimate

app = FastAPI(title="Prisma Studio")
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
)
executor = ThreadPoolExecutor(max_workers=1)
jobs = {}
lock = Lock()


@app.middleware("http")
async def local(request, call_next):
    if request.method == "POST" and request.headers.get("x-studio") != "1":
        return Response(status_code=403)
    return await call_next(request)


def load(key):
    try:
        return Archive().load(key)
    except KeyError as exc:
        raise HTTPException(404, "Run unavailable") from exc


@app.get("/runs")
def recent():
    with closing(sqlite3.connect(Archive().path)) as db:
        return [
            {"id": key, "question": question, "status": status, "count": count}
            for key, question, status, count in db.execute("""
        SELECT id,json_extract(snapshot,'$.question'),json_extract(snapshot,'$.status'),
        json_array_length(snapshot,'$.rounds') FROM runs ORDER BY rowid DESC LIMIT 100""")
        ]


@app.get("/runs/{key}")
def result(key: str):
    state = load(key)
    return {"state": state, "report": report(state)}


def bundle(s):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("report.txt", report(s))
        z.writestr("archive.json", json.dumps(s, ensure_ascii=False, indent=2))
        if s.get("study"):
            z.writestr(
                "screening.jsonl",
                "".join(
                    json.dumps(doc["screening"]) + "\n"
                    for doc in s["documents"].values()
                ),
            )
            z.writestr("study.json", json.dumps(s["study"], indent=2))
        for name, rows in [
            (
                "claims",
                [["ID", "Claim", "Source", "Section", "Offset", "Quote"]]
                + [
                    [k, c["claim"], c["source"], c["heading"], c["offset"], c["quote"]]
                    for k, c in s["claims"].items()
                ],
            ),
            ("graph", [["Origin", "Relation", "Target"], *s["edges"]]),
            (
                "sources",
                [["Title", "URL", "DOI", "Source"]]
                + [
                    [
                        d["title"],
                        d.get("url", ""),
                        d.get("doi", ""),
                        d.get("source", ""),
                    ]
                    for d in s["documents"].values()
                ],
            ),
        ]:
            buf = io.StringIO()
            writer = csv.writer(buf)
            for row in rows:
                writer.writerow(
                    [
                        "'" + v
                        if isinstance(v, str)
                        and v.lstrip().startswith(("=", "+", "-", "@"))
                        else v
                        for v in row
                    ]
                )
            z.writestr(name + ".csv", buf.getvalue())
    return output.getvalue()


@app.get("/runs/{key}/export")
def download(key: str):
    return Response(
        bundle(load(key)),
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=prisma.zip"},
    )


class Check(BaseModel):
    rows: list[Estimate]
    reported: float
    tolerance: float


@app.post("/replicate")
def reproduce(data: Check):
    try:
        return replicate(
            [r.model_dump() for r in data.rows], data.reported, data.tolerance
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def work(job, raw, images, options):
    def progress(message):
        job["message"] = message

    try:
        progress("Preparing research plan")
        uploads = []
        if raw and raw.lstrip().startswith(b"{"):
            options["seeds"] = intake.review_seeds(raw)
        elif raw:
            uploads = [intake.pdf(raw, images)]
        state = run(
            **options,
            search=intake.discover,
            extended=True,
            uploads=uploads,
            progress=progress,
            cancelled=job["cancel"].is_set,
        )
        job["run"] = state["id"]
    except Exception as exc:  # noqa: BLE001 - surface failures across the thread boundary
        job["error"] = (
            str(exc)[:180] if isinstance(exc, ValueError) else type(exc).__name__
        )
    finally:
        job["finished"] = time.time()


@app.post("/jobs")
def start(
    question: str = Form(min_length=1, max_length=1000),
    rounds: int = Form(2, ge=1, le=8),
    width: int = Form(3, ge=1, le=10),
    resume: str = Form(""),
    redirect: str = Form(""),
    refresh: bool = Form(False),
    web: bool = Form(False),
    images: bool = Form(False),
    paper: UploadFile | None = None,
):
    if resume and load(resume).get("study"):
        raise HTTPException(409, "Strict studies are immutable")
    raw = paper.file.read(12000001) if paper else None
    if raw and len(raw) > 12000000:
        raise HTTPException(413, "12 MB limit")
    with lock:
        for key in list(jobs):
            if jobs[key].get("finished", time.time()) < time.time() - 3600:
                del jobs[key]
        if any("finished" not in j for j in jobs.values()):
            raise HTTPException(409, "An investigation is already active")
        token = uuid.uuid4().hex
        jobs[token] = {"message": "Queued", "cancel": Event()}
        executor.submit(
            work,
            jobs[token],
            raw,
            images,
            {
                "question": question,
                "rounds": rounds,
                "width": width,
                "resume": resume or None,
                "redirect": redirect,
                "refresh": refresh,
                "web": web,
            },
        )
    return {"token": token}


@app.get("/jobs/{token}")
def status(token: str):
    if token not in jobs:
        raise HTTPException(404, "Job expired")
    return {k: v for k, v in jobs[token].copy().items() if k != "cancel"}


@app.post("/jobs/{token}/cancel")
def cancel(token: str):
    if token not in jobs:
        raise HTTPException(404, "Job expired")
    jobs[token]["cancel"].set()
    return {"message": "Stopping after current operation"}


app.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)
