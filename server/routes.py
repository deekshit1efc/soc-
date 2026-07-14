"""L4 — HTTP routes.

The router is intentionally thin: it validates input via pydantic, converts to
the L3 domain types, delegates the actual reasoning to the L5 `Adjudicator`,
and maps the trusted `Decision` back onto the wire response. All wiring of the
concrete adjudicator happens in `app.py` via a dependency override.
"""
from __future__ import annotations

import shutil
import tempfile

from fastapi import APIRouter, Depends, File, UploadFile

from agent import Adjudicator
from engines.types import ValidatedDetections
from inference.yolo import detect_image, detect_video
from server.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    HealthResponse,
    RiskEventOut,
)

router = APIRouter()


def get_adjudicator() -> Adjudicator:
    """Dependency placeholder; overridden at app startup with a wired instance."""
    raise RuntimeError("Adjudicator dependency is not configured")


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health(adjudicator: Adjudicator = Depends(get_adjudicator)) -> HealthResponse:
    backend = "heuristic" if adjudicator._provider is None else "freellmapi"
    return HealthResponse(status="ok", reasoning_backend=backend)


@router.post("/analyze", response_model=AnalyzeResponse, tags=["pipeline"])
def analyze(
    request: AnalyzeRequest,
    adjudicator: Adjudicator = Depends(get_adjudicator),
) -> AnalyzeResponse:
    decision = adjudicator.decide(request.to_domain(), request.context())
    event = decision.event

    return AnalyzeResponse(
        event=RiskEventOut(
            frame_index=getattr(event, "frame_index", request.frame_index),
            risk=event.risk,
            label=event.label,
            summary=event.summary,
        ),
        sanitized=decision.sanitized,
        used_fallback=decision.used_fallback,
    )


@router.post("/analyze-image", response_model=AnalyzeResponse, tags=["pipeline"])
async def analyze_image(
    image: UploadFile = File(...),
    adjudicator: Adjudicator = Depends(get_adjudicator),
) -> AnalyzeResponse:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
        shutil.copyfileobj(image.file, temp)
        temp_path = temp.name

    detections = detect_image(temp_path)

    validated = ValidatedDetections(
        frame_index=0,
        items=detections,
        dropped=0,
    )

    decision = adjudicator.decide(
        validated,
        {"scene": image.filename},
    )

    event = decision.event

    return AnalyzeResponse(
        event=RiskEventOut(
            frame_index=event.frame_index,
            risk=event.risk,
            label=event.label,
            summary=event.summary,
        ),
        sanitized=decision.sanitized,
        used_fallback=decision.used_fallback,
    )
@router.post("/analyze-video", tags=["pipeline"])
async def analyze_video(
    video: UploadFile = File(...),
    adjudicator: Adjudicator = Depends(get_adjudicator),
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp:
        shutil.copyfileobj(video.file, temp)
        temp_path = temp.name

    frames = detect_video(temp_path)

    results = []

    for frame_index, detections in frames:
        validated = ValidatedDetections(
            frame_index=frame_index,
            items=detections,
            dropped=0,
        )

        decision = adjudicator.decide(
            validated,
            {"scene": video.filename},
        )

        event = decision.event

        results.append(
            {
                "frame_index": event.frame_index,
                "risk": event.risk,
                "label": event.label,
                "summary": event.summary,
            }
        )

    return {"frames": results}