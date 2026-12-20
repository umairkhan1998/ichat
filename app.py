import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from pipeline import ask_claude, quick_search

app = FastAPI(title="UK HS Code Chatbot")

# Conversations kept in memory: session_id -> messages
sessions = {}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    deep_think: bool = True


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")


def stream_reply(request, session_id):
    # Quick mode is one-shot, so it doesn't use or change the conversation
    if not request.deep_think:
        try:
            yield from quick_search(request.message)
        except Exception as e:
            yield f"\n\nError: {e}"
        return

    # Work on a copy and save it only when the whole turn succeeds
    messages = sessions.get(session_id, []) + [{"role": "user", "content": request.message}]
    try:
        yield from ask_claude(messages)
    except Exception as e:
        yield f"\n\nError: {e}"
        return
    sessions[session_id] = messages


@app.post("/chat")
def chat(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    return StreamingResponse(
        stream_reply(request, session_id),
        media_type="text/plain; charset=utf-8",
        headers={"X-Session-Id": session_id},
    )


@app.delete("/chat/{session_id}")
def clear_chat(session_id: str):
    sessions.pop(session_id, None)
    return {"status": "cleared"}
