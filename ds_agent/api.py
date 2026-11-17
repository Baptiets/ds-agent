"""API FastAPI : envoyer un CSV, recevoir la synthèse de l'agent et ses graphiques."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ds_agent import __version__
from ds_agent.agent import DEFAULT_QUESTION, run_agent
from ds_agent.config import Settings, get_settings
from ds_agent.llm import MissingAPIKeyError, get_embeddings, get_llm
from ds_agent.session import DataSession

app = FastAPI(
    title="ds-agent",
    version=__version__,
    description="Agent data scientist : CSV → analyse autonome par un LLM avec outils → synthèse.",
)


class StepOut(BaseModel):
    tool_name: str
    tool_args: dict
    output: str
    error: bool


class AnalyzeResponse(BaseModel):
    run_id: str
    report: str
    stopped_early: bool
    steps: list[StepOut]
    charts: list[str]


def llm_dependency(settings: Settings = Depends(get_settings)):
    try:
        return get_llm(settings)
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def embeddings_dependency(settings: Settings = Depends(get_settings)):
    try:
        return get_embeddings(settings)
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    file: UploadFile = File(..., description="Fichier CSV à analyser"),
    question: str = Form(DEFAULT_QUESTION),
    dictionary: UploadFile | None = File(None, description="Dictionnaire de données (.md ou .txt), optionnel"),
    settings: Settings = Depends(get_settings),
    llm=Depends(llm_dependency),
    embeddings=Depends(embeddings_dependency),
) -> AnalyzeResponse:
    content = await file.read()
    if len(content) > settings.ds_agent_max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Fichier trop volumineux (max {settings.ds_agent_max_upload_mb} Mo).")

    dictionary_text = (await dictionary.read()).decode("utf-8", errors="replace") if dictionary else None
    run_id = uuid.uuid4().hex[:12]

    try:
        session = DataSession.from_csv(
            content,
            output_dir=settings.ds_agent_output_dir / run_id,
            dataset_name=file.filename or "dataset.csv",
            dictionary_text=dictionary_text,
            embeddings=embeddings,
        )
    except Exception as exc:  # CSV illisible, encodage, etc.
        raise HTTPException(status_code=400, detail=f"CSV illisible : {exc}") from exc

    try:
        result = run_agent(question, session, llm, max_steps=settings.ds_agent_max_steps)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc

    return AnalyzeResponse(
        run_id=run_id,
        report=result.report,
        stopped_early=result.stopped_early,
        steps=[StepOut(**vars(step)) for step in result.steps],
        charts=[f"/charts/{run_id}/{Path(p).name}" for p in result.charts],
    )


@app.get("/charts/{run_id}/{filename}")
def get_chart(run_id: str, filename: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    base = settings.ds_agent_output_dir.resolve()
    path = (base / run_id / filename).resolve()
    if base not in path.parents or path.suffix != ".png" or not path.is_file():
        raise HTTPException(status_code=404, detail="Graphique introuvable.")
    return FileResponse(path, media_type="image/png")
