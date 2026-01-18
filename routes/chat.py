"""Chat completion endpoint"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from engine.llm_engine import llm_engine

router = APIRouter()


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str = None
    max_tokens: int = 256
    temperature: float = 0.7


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class ChatResponse(BaseModel):
    id: str = "chat-0"
    object: str = "chat.completion"
    choices: list[ChatChoice]
    model: str


@router.post("/chat")
async def chat_completion(request: ChatRequest) -> ChatResponse:
    try:
        # Switch model if requested
        if request.model and request.model != llm_engine.current_model:
            await llm_engine.load_model(request.model)
        
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        response_text = await llm_engine.generate(
            messages=messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )
        
        return ChatResponse(
            choices=[ChatChoice(message=ChatMessage(role="assistant", content=response_text))],
            model=llm_engine.current_model or "unknown",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
