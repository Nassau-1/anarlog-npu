"""FastAPI app and ASR engine lifespan."""

from contextlib import asynccontextmanager
import os

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from .batch import router as batch_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    from .asr import load_engine

    kind = os.environ.get("ANARLOG_NPU_ENGINE", "npu")
    app.state.engine = await run_in_threadpool(load_engine, kind)
    try:
        yield
    finally:
        close = getattr(app.state.engine, "close", None)
        if close is not None:
            await run_in_threadpool(close)
        del app.state.engine


app = FastAPI(lifespan=lifespan)
app.include_router(batch_router)

try:
    from .live import router as live_router
except ModuleNotFoundError as error:
    if error.name != f"{__package__}.live":
        raise
else:
    app.include_router(live_router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
