import json
import os
import uuid
import streamlit as st
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.types import Command
from backend import (
    DOCS_DIR,
    chatbot,
    ingest_pdf_to_faiss,
    retrieve_all_threads,
)

st.set_page_config(page_title="Agentic Chatbot with LangGraph", page_icon="🤖", layout="centered")

# ---------------------------------------------------------
# 1. Utility Functions (UUID Generation, Text Extraction, Thread & HITL Helpers)
# ---------------------------------------------------------
def generate_thread_id() -> str:
    return str(uuid.uuid4())

def extract_text(message) -> str:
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

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []

def add_thread(thread_id: str):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def load_conversation(thread_id: str):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])

def get_pending_interrupt(thread_id: str) -> dict | None:
    """Checks LangGraph state snapshot for any paused HITL interrupt() payload."""
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    if not state or not getattr(state, "tasks", None):
        return None
    for task in state.tasks:
        interrupts = getattr(task, "interrupts", None)
        if interrupts:
            val = interrupts[0].value
            if isinstance(val, dict):
                return val
            return {"question": str(val)}
    return None

def format_messages_for_ui(messages) -> list[dict]:
    """Reconstructs chat history including tool calls saved in SQLite."""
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

            text_content = extract_text(msg).strip()
            if text_content:
                formatted.append({
                    "role": "assistant",
                    "content": text_content,
                    "provider": msg.response_metadata.get("routed_provider", ""),
                    "tool_steps": list(pending_tools),
                })
                pending_tools = []
        elif isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", "")
            raw_output = extract_text(msg) or str(msg.content)
            matched = False
            for step in pending_tools:
                if step["name"] == tool_name and not step["output"]:
                    step["output"] = raw_output
                    matched = True
                    break
            if not matched:
                pending_tools.append({
                    "name": tool_name or "tool",
                    "args": {},
                    "output": raw_output,
                })

    return formatted

def render_tool_expander(tool_steps: list[dict]):
    """Renders a ChatGPT-style collapsible 'Thought / Used tools' drawer."""
    if not tool_steps:
        return
    tool_names = ", ".join(dict.fromkeys(step["name"] for step in tool_steps))
    with st.status(f"Thought • Used `{tool_names}`", state="complete", expanded=False):
        for i, step in enumerate(tool_steps, 1):
            st.markdown(f"**Step {i}: Calling `{step['name']}`**")
            if step.get("args"):
                st.code(json.dumps(step["args"], indent=2), language="json")
            if step.get("output"):
                st.markdown("**Tool Output:**")
                st.code(str(step["output"])[:1200], language="text")

def run_and_stream_graph(graph_input, thread_id: str, initial_tool_label: str | None = None):
    """Streams LangGraph execution (both normal messages and Command(resume=...)) with tool status."""
    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None, "tools_used": [], "seen_tool_ids": set()}

        if initial_tool_label:
            status_holder["box"] = st.status(
                initial_tool_label,
                state="running",
                expanded=True,
            )

        def stream_agent_response():
            for chunk, metadata in chatbot.stream(
                graph_input,
                config=config,
                stream_mode="messages",
            ):
                node_name = metadata.get("langgraph_node", "")

                # Case 1: LLM invokes a tool
                if isinstance(chunk, AIMessageChunk) and node_name == "chatbot":
                    tool_calls = getattr(chunk, "tool_calls", None) or []
                    for tc in tool_calls:
                        tc_name = tc.get("name")
                        tc_id = tc.get("id") or f"{tc_name}_{len(status_holder['tools_used'])}"
                        if tc_name and tc_id not in status_holder["seen_tool_ids"]:
                            status_holder["seen_tool_ids"].add(tc_id)
                            status_holder["tools_used"].append(tc_name)

                            if status_holder["box"] is None:
                                status_holder["box"] = st.status(
                                    f"Using `{tc_name}`...",
                                    state="running",
                                    expanded=True,
                                )
                            else:
                                status_holder["box"].update(
                                    label=f"Using `{tc_name}`...",
                                    state="running",
                                )

                            with status_holder["box"]:
                                st.markdown(f"**Calling Tool:** `{tc_name}`")
                                if tc.get("args"):
                                    st.code(json.dumps(tc["args"], indent=2), language="json")

                    text_piece = extract_text(chunk)
                    if text_piece:
                        yield text_piece

                # Case 2: ToolNode finishes executing and returns ToolMessage
                elif isinstance(chunk, ToolMessage) and node_name == "tools":
                    tool_name = getattr(chunk, "name", "tool")
                    tool_output = extract_text(chunk) or str(chunk.content)
                    if tool_name not in status_holder["tools_used"]:
                        status_holder["tools_used"].append(tool_name)

                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"Completed `{tool_name}`",
                            state="running",
                            expanded=True,
                        )
                    else:
                        status_holder["box"].update(
                            label=f"Completed `{tool_name}`",
                            state="running",
                        )

                    with status_holder["box"]:
                        st.markdown(f"**Output from `{tool_name}`:**")
                        st.code(str(tool_output)[:1200], language="text")

        try:
            ai_message = st.write_stream(stream_agent_response())

            # Check if the graph paused at a Human-in-the-Loop interrupt()
            pending_hitl = get_pending_interrupt(thread_id)
            if pending_hitl is not None:
                if status_holder["box"] is not None:
                    status_holder["box"].update(
                        label="Paused • Waiting for human approval (`purchase_stock`)",
                        state="running",
                        expanded=False,
                    )
                st.rerun()

            if status_holder["box"] is not None:
                used_summary = ", ".join(dict.fromkeys(status_holder["tools_used"])) or "tools"
                status_holder["box"].update(
                    label=f"Thought • Used `{used_summary}`",
                    state="complete",
                    expanded=False,
                )

            latest_msgs = load_conversation(thread_id)
            rebuilt_history = format_messages_for_ui(latest_msgs)
            if rebuilt_history:
                st.session_state["message_history"] = rebuilt_history
                last_entry = rebuilt_history[-1]
                if last_entry.get("provider"):
                    st.caption(f"⚡ {last_entry['provider']}")
            elif ai_message:
                st.session_state["message_history"].append({
                    "role": "assistant",
                    "content": ai_message,
                    "provider": "",
                    "tool_steps": [],
                })
        except Exception as err:
            if status_holder["box"] is not None:
                status_holder["box"].update(label="Execution failed", state="error", expanded=True)
            st.error(f"Error: {err}")

# ---------------------------------------------------------
# 2. Session State Setup (Hydrates from SQLite on Refresh)
# ---------------------------------------------------------
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "thread_id" not in st.session_state:
    if st.session_state["chat_threads"]:
        st.session_state["thread_id"] = st.session_state["chat_threads"][-1]
    else:
        st.session_state["thread_id"] = generate_thread_id()

if "message_history" not in st.session_state:
    saved_msgs = load_conversation(st.session_state["thread_id"])
    st.session_state["message_history"] = format_messages_for_ui(saved_msgs)

if "indexed_files" not in st.session_state:
    st.session_state["indexed_files"] = []

add_thread(st.session_state["thread_id"])

# ---------------------------------------------------------
# 3. Sidebar UI ("My Conversations", "New Chat", Clickable UUIDs)
# ---------------------------------------------------------
st.sidebar.title("My Conversations")

if st.sidebar.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

if st.session_state["indexed_files"]:
    st.sidebar.divider()
    st.sidebar.caption("📄 Indexed PDFs (FAISS):")
    for fname in st.session_state["indexed_files"]:
        st.sidebar.markdown(f"- `{fname}`")

st.sidebar.divider()

for tid in st.session_state["chat_threads"][::-1]:
    is_active = tid == st.session_state["thread_id"]
    if st.sidebar.button(
        tid,
        key=f"btn_{tid}",
        type="primary" if is_active else "secondary",
        use_container_width=True,
    ):
        st.session_state["thread_id"] = tid
        messages = load_conversation(tid)
        st.session_state["message_history"] = format_messages_for_ui(messages)
        st.rerun()

# ---------------------------------------------------------
# 4. Main Chat Area ("Agentic Chatbot with LangGraph")
# ---------------------------------------------------------
st.title("Agentic Chatbot with LangGraph")
st.caption(f"Current Thread ID: `{st.session_state['thread_id']}`")

# Render existing conversation history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("tool_steps"):
            render_tool_expander(message["tool_steps"])
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("provider"):
            st.caption(f"⚡ {message['provider']}")

# ---------------------------------------------------------
# 5. Human-in-the-Loop (HITL) Approval Card When Paused
# ---------------------------------------------------------
pending_interrupt = get_pending_interrupt(st.session_state["thread_id"])

if pending_interrupt is not None:
    question_text = pending_interrupt.get("question", "Approve this sensitive action? (yes/no)")

    with st.chat_message("assistant"):
        st.markdown("⚠️ **This stock purchase requires your approval. Use the Approve Purchase or Reject Purchase button below.**")

    st.warning(f"👋 **Human approval required**\n\n{question_text}")

    col1, col2 = st.columns(2)
    with col1:
        approve_clicked = st.button("✅ Approve Purchase", type="primary", use_container_width=True)
    with col2:
        reject_clicked = st.button("❌ Reject Purchase", type="secondary", use_container_width=True)

    if approve_clicked:
        st.toast("Executing simulated stock purchase...", icon="📈")
        st.balloons()
        run_and_stream_graph(
            Command(resume="yes"),
            st.session_state["thread_id"],
            initial_tool_label="Using `purchase_stock` (Approved)...",
        )
        st.rerun()

    if reject_clicked:
        st.toast("Stock purchase order cancelled.", icon="🛑")
        run_and_stream_graph(
            Command(resume="no"),
            st.session_state["thread_id"],
            initial_tool_label="Cancelling `purchase_stock`...",
        )
        st.rerun()

# ---------------------------------------------------------
# 6. Chat Input with '+' PDF Attachment Button
# ---------------------------------------------------------
submission = st.chat_input(
    "Type here",
    accept_file=True,
    file_type=["pdf"],
    disabled=(pending_interrupt is not None),
)

if submission:
    user_text = submission.text.strip()
    uploaded_files = submission.files

    attached_names = []
    if uploaded_files:
        for uploaded_pdf in uploaded_files:
            save_path = os.path.join(DOCS_DIR, uploaded_pdf.name)
            with open(save_path, "wb") as f:
                f.write(uploaded_pdf.getbuffer())

            with st.status(f"Indexing `{uploaded_pdf.name}` into FAISS vector store...", expanded=True) as idx_status:
                num_chunks = ingest_pdf_to_faiss(save_path)
                idx_status.update(
                    label=f"Indexed `{uploaded_pdf.name}` ({num_chunks} chunks stored in FAISS)",
                    state="complete",
                    expanded=False,
                )

            attached_names.append(uploaded_pdf.name)
            if uploaded_pdf.name not in st.session_state["indexed_files"]:
                st.session_state["indexed_files"].append(uploaded_pdf.name)

    if attached_names and not user_text:
        prompt_for_agent = f"I just uploaded {', '.join(attached_names)}. Please summarize the key points from this document."
        display_user_msg = f"📎 Attached: `{', '.join(attached_names)}`"
    elif attached_names and user_text:
        prompt_for_agent = f"[Uploaded PDF: {', '.join(attached_names)}]\n{user_text}"
        display_user_msg = f"📎 `{', '.join(attached_names)}`\n\n{user_text}"
    else:
        prompt_for_agent = user_text
        display_user_msg = user_text

    st.session_state["message_history"].append({
        "role": "user",
        "content": display_user_msg,
        "provider": "",
        "tool_steps": [],
    })
    with st.chat_message("user"):
        st.markdown(display_user_msg)

    run_and_stream_graph(
        {"messages": [HumanMessage(content=prompt_for_agent)]},
        st.session_state["thread_id"],
    )