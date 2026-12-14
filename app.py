import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from pipeline import ask_claude, quick_search

app = FastAPI(title="UK HS Code Chatbot")

# Conversations kept in memory: session_id -> messages
sessions = {}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    deep_think: bool = True


class ChatResponse(BaseModel):
    session_id: str
    reply: str


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())

    # Quick mode: heading from Claude, then list every HS6 and UK code under it.
    # It is one-shot, so it doesn't use or change the conversation.
    if not request.deep_think:
        try:
            reply = quick_search(request.message)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        return ChatResponse(session_id=session_id, reply=reply)

    messages = sessions.setdefault(session_id, [])

    start = len(messages)
    messages.append({"role": "user", "content": request.message})

    try:
        reply = ask_claude(messages)
    except Exception as e:
        # Remove this failed turn so the conversation stays valid
        del messages[start:]
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(session_id=session_id, reply=reply)


@app.delete("/chat/{session_id}")
def clear_chat(session_id: str):
    sessions.pop(session_id, None)
    return {"status": "cleared"}
