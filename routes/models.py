"""Models management endpoint"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from config import settings
from engine.llm_engine import llm_engine

router = APIRouter()


class ModelInfo(BaseModel):
    id: str
    loaded: bool


class ModelsResponse(BaseModel):
    current: str | None
    available: list[ModelInfo]


class SwitchModelRequest(BaseModel):
    model: str


@router.get("/models")
async def list_models() -> ModelsResponse:
    return ModelsResponse(
        current=llm_engine.current_model,
        available=[
            ModelInfo(id=m, loaded=m == llm_engine.current_model)
            for m in settings.available_llm_models
        ]
    )


@router.post("/models/switch")
async def switch_model(request: SwitchModelRequest):
    if request.model not in settings.available_llm_models:
        raise HTTPException(status_code=400, detail=f"Unknown model: {request.model}")
    
    await llm_engine.load_model(request.model)
    return {"status": "ok", "model": llm_engine.current_model}
