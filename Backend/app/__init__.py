"""The demo website (Part D): web routes here, logic in app/core.py, pages in ../frontend/.

Start it from Backend/:  python -m app   (see app/__main__.py)
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU only: the GPU belongs to training (set before torch loads)

from pathlib import Path                                             # noqa: E402

from fastapi import FastAPI, HTTPException, Request                  # noqa: E402
from fastapi.staticfiles import StaticFiles                          # noqa: E402
from starlette.concurrency import run_in_threadpool                  # noqa: E402

from app import core                                                 # noqa: E402

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


def answer(function, *args):
    """Run one core function and turn its errors into clear HTTP errors."""
    try:
        return core.clean(function(*args))
    except KeyError as error:
        raise HTTPException(404, str(error.args[0])) from error
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(400, str(error)) from error


def create_app():
    """JSON under /api, the files of frontend/ at /. No /docs, /redoc or
    /openapi.json: the docs page loads its files from the internet."""
    web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @web.get("/api/models")
    def models():
        return answer(lambda: {"data_dir": str(core.DATA_DIR), "models": core.list_models()})

    @web.get("/api/cases")
    def cases(stem: str):
        return answer(core.cases, stem)

    @web.get("/api/predict")
    def predict_test(stem: str, test: int):
        return answer(core.predict_test, stem, test)

    @web.post("/api/predict")
    async def predict_upload(stem: str, request: Request):
        body = await request.body()          # the raw file bytes (no form parsing needed)
        return await run_in_threadpool(answer, core.predict_upload, stem, body)

    @web.get("/api/triage")
    def triage(stem: str):
        return answer(core.triage, stem)

    @web.get("/api/benchmark")
    def benchmark():
        return answer(core.benchmark)

    @web.get("/api/confusion")
    def confusion(model: str, dataset: str):
        return answer(core.confusion, model, dataset)

    # Last, so it never hides /api: every other path is a file of frontend/.
    web.mount("/", StaticFiles(directory=FRONTEND, html=True), name="site")
    return web
