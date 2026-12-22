import json
import os
import shutil
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.types import Command
from pydantic import BaseModel

from backend import (
    DOCS_DIR,
    chatbot,
    delete_thread_data,
    generate_thread_title,
    get_thread_title,
    ingest_pdf_to_faiss,
    retrieve_all_threads_with_titles,
    save_thread_title,
    touch_thread,
)

app = FastAPI(title="Agentic Chatbot API", version="1.0.0")

# Allow React dev servers (Vite/Next) and your deployed frontend origin
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
if os.getenv("FRONTEND_URL"):
    ALLOWED_ORIGINS.append(os.getenv("FRONTEND_URL").rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Request Models
# ---------------------------------------------------------
class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ResumeRequest(BaseModel):
    thread_id: str
    decision: str  # "yes" or "no"


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def extract_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def get_pending_interrupt(thread_id: str) -> dict | None:
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    if not state or not getattr(state, "tasks", None):
        return None
    for task in state.tasks:
        interrupts = getattr(task, "interrupts", None)
        if interrupts:
            val = interrupts[0].value
            return val if isinstance(val, dict) else {"question": str(val)}
    return None


def format_messages(messages: list[Any]) -> list[dict]:
    formatted = []
    pending_tools = []

    for msg in messages:
        if isinstance(msg, HumanMessage):
            pending_tools = []
            formatted.append({
                "role": "user",
                "content": extract_text(msg),
                "provider": "",
                "tool_steps": [],
            })
        elif isinstance(msg, AIMessage):
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    pending_tools.append({
                        "name": tc.get("name", "unknown_tool"),
                        "args": tc.get("args", {}),
                        "output": "",
                    })
            text = extract_text(msg).strip()
            if text:
                formatted.append({
                    "role": "assistant",
                    "content": text,
                    "provider": msg.response_metadata.get("routed_provider", ""),
                    "tool_steps": list(pending_tools),
                })
                pending_tools = []
        elif isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", "") or "tool"
            raw_output = extract_text(msg) or str(msg.content)
            matched = False
            for step in pending_tools:
                if step["name"] == tool_name and not step["output"]:
                    step["output"] = raw_output
                    matched = True
                    break
            if not matched:
                pending_tools.append({"name": tool_name, "args": {}, "output": raw_output})

    return formatted


def sse_event(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


def stream_graph_events(graph_input: Any, thread_id: str):
    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
        "run_name": "api_chat_turn",
    }
    seen_tool_ids: set[str] = set()

    try:
        for mode, payload in chatbot.stream(
            graph_input,
            config=config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                chunk, metadata = payload
                node_name = metadata.get("langgraph_node", "")

                if isinstance(chunk, AIMessageChunk) and node_name == "chatbot":
                    for tc in getattr(chunk, "tool_calls", None) or []:
                        tc_name = tc.get("name")
                        tc_id = tc.get("id") or f"{tc_name}_{len(seen_tool_ids)}"
                        if tc_name and tc_id not in seen_tool_ids:
                            seen_tool_ids.add(tc_id)
                            yield sse_event("tool_call", {
                                "id": tc_id,
                                "name": tc_name,
                                "args": tc.get("args", {}),
                            })

                    text_piece = extract_text(chunk)
                    if text_piece:
                        yield sse_event("token", {"text": text_piece})

                elif isinstance(chunk, ToolMessage) and node_name == "tools":
                    yield sse_event("tool_result", {
                        "name": getattr(chunk, "name", "tool"),
                        "output": (extract_text(chunk) or str(chunk.content))[:1500],
                    })

            elif mode == "updates" and isinstance(payload, dict) and "__interrupt__" in payload:
                interrupts = payload["__interrupt__"]
                if interrupts:
                    val = interrupts[0].value
                    yield sse_event("interrupt", val if isinstance(val, dict) else {"question": str(val)})

        # Send final provider badge if available
        state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
        msgs = state.values.get("messages", [])
        provider = ""
        if msgs and isinstance(msgs[-1], AIMessage):
            provider = msgs[-1].response_metadata.get("routed_provider", "")

        yield sse_event("done", {"provider": provider})

    except Exception as exc:
        print(f"[Stream error | thread={thread_id}] {type(exc).__name__}: {exc}")
        yield sse_event("error", {"message": "Something went wrong while generating the response."})
        yield sse_event("done", {"provider": ""})


# ---------------------------------------------------------
# Routes
# ---------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/threads")
def list_threads():
    return {"threads": retrieve_all_threads_with_titles()}


@app.get("/threads/{thread_id}")
def get_thread(thread_id: str):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", []) if state else []
    return {
        "thread_id": thread_id,
        "messages": format_messages(messages),
        "pending_interrupt": get_pending_interrupt(thread_id),
    }


@app.delete("/threads/{thread_id}")
def delete_thread(thread_id: str):
    delete_thread_data(thread_id)
    return {"deleted": thread_id}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    if not get_thread_title(req.thread_id):
        title = generate_thread_title(req.message)
        save_thread_title(req.thread_id, title)
    else:
        touch_thread(req.thread_id)

    return StreamingResponse(
        stream_graph_events(
            {"messages": [HumanMessage(content=req.message)]},
            req.thread_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/chat/resume")
def chat_resume(req: ResumeRequest):
    if get_pending_interrupt(req.thread_id) is None:
        raise HTTPException(status_code=409, detail="No pending approval found for this thread.")

    return StreamingResponse(
        stream_graph_events(
            Command(resume=req.decision),
            req.thread_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = os.path.join(DOCS_DIR, os.path.basename(file.filename))
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks_indexed = ingest_pdf_to_faiss(save_path)
    return {
        "filename": os.path.basename(file.filename),
        "chunks_indexed": chunks_indexed,
    }
