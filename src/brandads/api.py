import re
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, HttpUrl

from brandads.pipeline import make_pipeline
from brandads.tracing import TracedClient, Tracer

load_dotenv()
Path("data").mkdir(exist_ok=True)

_jobs: dict[str, dict] = {}                      # in memory; a production service would use Redis or a database
_pool = ThreadPoolExecutor(max_workers=1)        # one ad at a time: rendering uses the whole CPU
_saver = SqliteSaver(sqlite3.connect("data/checkpoints.db", check_same_thread=False))
_client = anthropic.Anthropic()


@asynccontextmanager
async def lifespan(app: FastAPI):
    from brandads.retrieval import embedder
    embedder()  # load the embedding model once, not per request
    yield


app = FastAPI(title="Brand Ad Agents", lifespan=lifespan)


class AdRequest(BaseModel):
    url: HttpUrl
    name: str
    brief: str | None = None


def _run(job_id: str, req: AdRequest) -> None:
    job = _jobs[job_id]
    job["status"] = "running"
    started = time.perf_counter()
    tracer = Tracer()
    pipeline = make_pipeline(TracedClient(_client, tracer), checkpointer=_saver, tracer=tracer)
    state = {"brand_id": re.sub(r"[^a-z0-9]+", "", req.name.lower()), "name": req.name, "url": str(req.url),
             "brief": req.brief, "mode": "brief" if req.brief else "nobrief", "require_approval": False}
    config = {"configurable": {"thread_id": job_id}}
    try:
        for update in pipeline.stream(state, config, stream_mode="updates"):
            for node in update:
                job["node"] = node
        final = pipeline.get_state(config).values
        if final.get("video"):
            job.update(status="done", video=final["video"])
        else:
            job.update(status="failed", error="the script could not be made to fit 15 seconds")
    except Exception as e:  # the job reports the failure instead of crashing the worker
        job.update(status="failed", error=f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        summary = tracer.summary()
        job.update(seconds=round(time.perf_counter() - started, 1),
                   api_calls=sum(r["calls"] for r in summary.values()),
                   cost_usd=round(sum(r["cost"] for r in summary.values()), 4))
        tracer.save(Path("results/traces") / f"api_{job_id}.json")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ads", status_code=202)
def create_ad(req: AdRequest) -> dict:
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {"id": job_id, "status": "queued", "node": None, "name": req.name, "brief": req.brief}
    _pool.submit(_run, job_id, req)
    return {"job_id": job_id, "status_url": f"/ads/{job_id}"}


@app.get("/ads/{job_id}")
def get_ad(job_id: str) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job id")
    public = {k: v for k, v in job.items() if k != "video"}
    public["video_url"] = f"/ads/{job_id}/video" if job.get("video") else None
    return public


@app.get("/ads/{job_id}/video")
def get_video(job_id: str):
    job = _jobs.get(job_id)
    if job is None or not job.get("video"):
        raise HTTPException(404, "no video for this job (yet)")
    return FileResponse(job["video"], media_type="video/mp4", filename=Path(job["video"]).name)