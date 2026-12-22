import itertools
import os
import sqlite3
import numexpr as ne
import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_tavily import TavilySearch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt

load_dotenv()

assert os.getenv("GOOGLE_API_KEY"), "GOOGLE_API_KEY is missing from .env!"
assert os.getenv("OPENROUTER_API_KEY"), "OPENROUTER_API_KEY is missing from .env!"

# =========================================================
# 1. EMBEDDINGS & PERSISTENT FAISS VECTOR STORE SETUP
# =========================================================
FAISS_INDEX_DIR = "faiss_index"
DOCS_DIR = "documents"
os.makedirs(DOCS_DIR, exist_ok=True)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

def load_vector_store() -> FAISS | None:
    index_file = os.path.join(FAISS_INDEX_DIR, "index.faiss")
    if os.path.exists(index_file):
        return FAISS.load_local(
            FAISS_INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return None

def ingest_pdf_to_faiss(pdf_path: str) -> int:
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documents)
    if not chunks:
        return 0

    existing_store = load_vector_store()
    if existing_store is not None:
        existing_store.add_documents(chunks)
        existing_store.save_local(FAISS_INDEX_DIR)
    else:
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(FAISS_INDEX_DIR)

    return len(chunks)

# =========================================================
# 2. DEFINE TOOLS (HITL Purchase + RAG + Web + Math + Weather + Stocks)
# =========================================================

@tool
def purchase_stock(symbol: str, quantity: int) -> str:
    """
    Simulate purchasing shares of a company stock.
    ALWAYS requires human approval via LangGraph interrupt before executing.
    Args:
        symbol: Official stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'MSFT', 'NVDA').
        quantity: Number of shares to buy.
    """
    ticker = symbol.upper().strip()

    human_decision = interrupt(
        {
            "question": f"Approve buying {quantity} shares of {ticker}? (yes/no)",
            "symbol": ticker,
            "quantity": quantity,
        }
    )

    decision_str = str(human_decision).strip().lower()
    if decision_str not in {"yes", "y", "approve", "approved"}:
        return f"Stock purchase REJECTED by user: Order for {quantity} shares of {ticker} was cancelled."

    unit_price = None
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if api_key:
        try:
            resp = requests.get(
                "https://www.alphavantage.co/query",
                params={"function": "GLOBAL_QUOTE", "symbol": ticker, "apikey": api_key},
                timeout=8,
            )
            quote = resp.json().get("Global Quote", {})
            if "05. price" in quote:
                unit_price = float(quote["05. price"])
        except Exception:
            pass

    if unit_price is not None:
        total_cost = unit_price * quantity
        return (
            f"SIMULATED ORDER EXECUTED: Successfully purchased {quantity} shares of {ticker} "
            f"at ${unit_price:.2f}/share (Total Simulated Value: ${total_cost:,.2f})."
        )

    return (
        f"SIMULATED ORDER EXECUTED: Successfully purchased {quantity} shares of {ticker} "
        f"at current market price."
    )

@tool
def rag_search(query: str) -> str:
    """
    Search the uploaded PDF documents stored in the local FAISS vector database.
    Use this whenever the user asks questions about uploaded files, notes, or document content.
    """
    vector_store = load_vector_store()
    if vector_store is None:
        return "No documents are currently indexed in the FAISS vector database. Please upload a PDF first."

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    retrieved_docs = retriever.invoke(query)
    if not retrieved_docs:
        return "No relevant passages found in the stored documents for that query."

    formatted_chunks = []
    for i, doc in enumerate(retrieved_docs, 1):
        source = os.path.basename(doc.metadata.get("source", "uploaded_doc"))
        page = doc.metadata.get("page", "N/A")
        formatted_chunks.append(f"[Chunk {i} | Source: {source}, Page: {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted_chunks)

tavily_search_tool = TavilySearch(max_results=3, topic="general")

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression (supports +, -, *, /, **, sqrt, sin, cos, tan, log, exp)."""
    try:
        clean_expr = expression.replace("^", "**").strip()
        result = ne.evaluate(clean_expr).item()
        return f"Calculation Result for `{expression}` = {result}"
    except Exception as e:
        return f"Calculator error for '{expression}': {str(e)}"

@tool
def get_weather(city: str) -> str:
    """Fetch real-time current weather (temperature, humidity, wind, condition) for a given city."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return "Error: OPENWEATHER_API_KEY is missing in the .env file."

    try:
        resp = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=10,
        )
        data = resp.json()
        if resp.status_code != 200:
            return f"OpenWeather API error for '{city}': {data.get('message', 'Unknown error')}"

        return (
            f"Current Weather in {data['name']}, {data['sys'].get('country', '')}: "
            f"{data['weather'][0]['description'].capitalize()}, "
            f"Temperature: {data['main']['temp']}°C (Feels like {data['main']['feels_like']}°C), "
            f"Humidity: {data['main']['humidity']}%, Wind Speed: {data['wind']['speed']} m/s."
        )
    except Exception as e:
        return f"Failed to fetch weather for '{city}': {str(e)}"

@tool
def get_stock_price(symbol: str) -> str:
    """Fetch the real-time stock price for a company ticker symbol (e.g., 'AAPL', 'MSFT', 'TSLA')."""
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        return "Error: ALPHAVANTAGE_API_KEY is missing in the .env file."

    try:
        resp = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": "GLOBAL_QUOTE", "symbol": symbol.upper().strip(), "apikey": api_key},
            timeout=10,
        )
        data = resp.json()
        if "Note" in data or "Information" in data:
            return f"Alpha Vantage API rate limit reached: {data.get('Note') or data.get('Information')}"

        quote = data.get("Global Quote", {})
        if not quote or "05. price" not in quote:
            return f"No stock quote found for ticker symbol '{symbol}'."

        price = float(quote["05. price"])
        return (
            f"Ticker: {quote.get('01. symbol', symbol.upper())} | "
            f"Current Stock Price: ${price:.2f} | "
            f"Change: {quote.get('09. change', '0')} ({quote.get('10. change percent', '0%')}) | "
            f"Latest Trading Day: {quote.get('07. latest trading day', 'N/A')}."
        )
    except Exception as e:
        return f"Failed to fetch stock price for '{symbol}': {str(e)}"

tools = [purchase_stock, rag_search, tavily_search_tool, calculator, get_weather, get_stock_price]

# =========================================================
# 3. INITIALIZE LLMs & BIND TOOLS
# =========================================================
gemini_hydrogen = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    timeout=15,
    max_retries=0,
).bind_tools(tools)

gemini_lite = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    timeout=15,
    max_retries=0,
).bind_tools(tools)

openrouter_llm = ChatOpenRouter(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    timeout=15000,
    max_retries=0,
).bind_tools(tools)

llm_pool = [
    ("Gemini-Hydrogen", gemini_hydrogen),
    ("OpenRouter", openrouter_llm),
    ("Gemini-Lite", gemini_lite),
]
rr_cycle = itertools.cycle(range(len(llm_pool)))

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a helpful agentic AI assistant with access to tools: `purchase_stock` (requires human approval), "
        "`rag_search` (searches uploaded PDFs in FAISS), Tavily web search, a scientific calculator, "
        "real-time weather, and stock prices. "
        "When the user asks to buy or purchase shares of a company, convert the company name to its stock ticker "
        "(e.g., Apple -> AAPL, Google -> GOOGL, Microsoft -> MSFT) and call `purchase_stock(symbol, quantity)`. "
        "When asked about uploaded PDF documents, ALWAYS call `rag_search` first."
    )
)

# =========================================================
# 4. BUILD & COMPILE GRAPH WITH SQLITE PERSISTENCE
# =========================================================
def chatbot_node(state: MessagesState):
    idx = next(rr_cycle)
    ordered_pool = llm_pool[idx:] + llm_pool[:idx]
    messages_with_system = [SYSTEM_PROMPT] + state["messages"]

    last_error = None
    for provider_name, model in ordered_pool:
        try:
            full_response = None
            for chunk in model.stream(messages_with_system):
                full_response = chunk if full_response is None else full_response + chunk

            actual_model = full_response.response_metadata.get("model_name", "unknown")
            full_response.response_metadata["routed_provider"] = f"{provider_name} → {actual_model}"
            return {"messages": [full_response]}
        except Exception as e:
            print(f"[{provider_name} failed: {type(e).__name__}: {e}] -> Failing over...")
            last_error = e

    raise RuntimeError(f"All providers failed. Last error: {last_error}")

tool_node = ToolNode(tools)

conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

chatbot = builder.compile(checkpointer=checkpointer)

def retrieve_all_threads() -> list[str]:
    all_threads = []
    for checkpoint in checkpointer.list(None):
        tid = checkpoint.config["configurable"]["thread_id"]
        if tid not in all_threads:
            all_threads.append(tid)
    return all_threads

# =========================================================
# 5. THREAD METADATA (TITLES & DELETION)
# =========================================================
conn.execute(
    """
    CREATE TABLE IF NOT EXISTS thread_meta (
        thread_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """
)
conn.commit()


def get_thread_title(thread_id: str) -> str | None:
    row = conn.execute(
        "SELECT title FROM thread_meta WHERE thread_id = ?",
        (thread_id,),
    ).fetchone()
    return row[0] if row else None


def save_thread_title(thread_id: str, title: str) -> None:
    clean_title = title.strip().strip('"').strip("'")[:60] or "New Chat"
    conn.execute(
        """
        INSERT INTO thread_meta (thread_id, title, updated_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(thread_id) DO UPDATE SET
            title = excluded.title,
            updated_at = CURRENT_TIMESTAMP
        """,
        (thread_id, clean_title),
    )
    conn.commit()


def touch_thread(thread_id: str) -> None:
    conn.execute(
        "UPDATE thread_meta SET updated_at = CURRENT_TIMESTAMP WHERE thread_id = ?",
        (thread_id,),
    )
    conn.commit()


def generate_thread_title(user_message: str) -> str:
    """Generate a concise 3-5 word title using the lightweight model."""
    prompt = (
        "Summarize the following user message into a concise 3 to 5 word chat title. "
        "Do not use quotes, punctuation, or markdown.\n\n"
        f"Message: {user_message[:300]}"
    )
    try:
        resp = gemini_lite.invoke(prompt)
        content = resp.content
        if isinstance(content, list):
            content = "".join(
                b.get("text", "") for b in content if isinstance(b, dict)
            )
        title = str(content).strip().strip('"').strip("'")
        return title[:60] if title else user_message[:35].strip()
    except Exception:
        return user_message[:35].strip() + ("..." if len(user_message) > 35 else "")


def retrieve_all_threads_with_titles() -> list[dict]:
    """Returns threads ordered with most recently active first."""
    all_ids = retrieve_all_threads()
    meta_rows = conn.execute(
        "SELECT thread_id, title, updated_at FROM thread_meta"
    ).fetchall()
    meta_map = {row[0]: {"title": row[1], "updated_at": row[2]} for row in meta_rows}

    result = []
    for tid in all_ids:
        if tid in meta_map:
            result.append({
                "id": tid,
                "title": meta_map[tid]["title"],
                "updated_at": meta_map[tid]["updated_at"],
            })
        else:
            result.append({
                "id": tid,
                "title": f"Chat {tid[:8]}",
                "updated_at": "",
            })

    result.sort(key=lambda x: x["updated_at"] or "", reverse=True)
    return result


def delete_thread_data(thread_id: str) -> None:
    """Deletes LangGraph checkpoints, writes, and metadata for a thread."""
    conn.execute("DELETE FROM thread_meta WHERE thread_id = ?", (thread_id,))
    for table in ("checkpoints", "checkpoint_writes", "writes"):
        try:
            conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
        except sqlite3.OperationalError:
            pass
    conn.commit()
