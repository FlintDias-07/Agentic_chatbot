from contextvars import ContextVar
import itertools
import os
import re
import numexpr as ne
import psycopg
import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_postgres import PGVector
from langchain_tavily import TavilySearch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt
from psycopg.rows import dict_row
from rank_bm25 import BM25Okapi

load_dotenv()

assert os.getenv("GOOGLE_API_KEY"), "GOOGLE_API_KEY is missing from .env!"
assert os.getenv("OPENROUTER_API_KEY"), "OPENROUTER_API_KEY is missing from .env!"

RAW_DB_URL = os.getenv("DATABASE_URL", "").strip()
assert RAW_DB_URL, "DATABASE_URL is missing from .env!"

# langchain-postgres PGVector requires the postgresql+psycopg:// scheme
PGVECTOR_CONN = RAW_DB_URL.replace("postgres://", "postgresql+psycopg://", 1)
if PGVECTOR_CONN.startswith("postgresql://"):
    PGVECTOR_CONN = PGVECTOR_CONN.replace("postgresql://", "postgresql+psycopg://", 1)

# Holds the authenticated user's Supabase UUID for the current request/stream
current_user_id: ContextVar[str | None] = ContextVar("current_user_id", default=None)

# =========================================================
# 1. EMBEDDINGS & SUPABASE PGVECTOR STORE SETUP
# =========================================================
DOCS_DIR = "documents"
os.makedirs(DOCS_DIR, exist_ok=True)

COLLECTION_NAME = "agentic_chatbot_docs"

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

vector_store = PGVector(
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
    connection=PGVECTOR_CONN,
    use_jsonb=True,
)


def ingest_pdf_to_faiss(pdf_path: str, user_id: str | None = None) -> int:
    """Ingests a PDF into Supabase pgvector scoped to a specific user_id."""
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documents)
    if not chunks:
        return 0

    uid = user_id or current_user_id.get()
    if uid:
        for chunk in chunks:
            chunk.metadata["user_id"] = uid

    vector_store.add_documents(chunks)
    return len(chunks)


# =========================================================
# 2. DEFINE TOOLS (HITL Purchase + Hybrid RAG + Web + Math + Weather + Stocks)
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


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _fetch_user_chunks_from_pg(user_id: str | None) -> list[Document]:
    """Loads the authenticated user's chunks from Supabase langchain_pg_embedding for BM25."""
    with conn.cursor() as cur:
        if user_id:
            cur.execute(
                """
                SELECT e.document, e.cmetadata
                FROM langchain_pg_embedding e
                JOIN langchain_pg_collection c ON e.collection_id = c.uuid
                WHERE c.name = %s
                  AND e.cmetadata->>'user_id' = %s
                """,
                (COLLECTION_NAME, user_id),
            )
        else:
            cur.execute(
                """
                SELECT e.document, e.cmetadata
                FROM langchain_pg_embedding e
                JOIN langchain_pg_collection c ON e.collection_id = c.uuid
                WHERE c.name = %s
                """,
                (COLLECTION_NAME,),
            )
        rows = cur.fetchall()

    docs: list[Document] = []
    for row in rows:
        metadata = row["cmetadata"] or {}
        docs.append(Document(page_content=row["document"] or "", metadata=metadata))
    return docs


def _hybrid_rrf_search(query: str, user_id: str | None, k: int = 4, rrf_k: int = 60) -> list[Document]:
    """Combines pgvector semantic search with BM25 lexical search using Reciprocal Rank Fusion."""
    # 1. Dense semantic search via pgvector
    search_kwargs: dict = {"k": max(k * 2, 8)}
    if user_id:
        search_kwargs["filter"] = {"user_id": user_id}
    dense_docs = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs=search_kwargs,
    ).invoke(query)

    # 2. Lexical keyword search via BM25
    corpus_docs = _fetch_user_chunks_from_pg(user_id)
    bm25_docs: list[Document] = []
    if corpus_docs:
        tokenized_corpus = [_tokenize(d.page_content) for d in corpus_docs]
        tokenized_query = _tokenize(query)
        if tokenized_query:
            bm25 = BM25Okapi(tokenized_corpus)
            scores = bm25.get_scores(tokenized_query)
            ranked = sorted(
                zip(corpus_docs, scores),
                key=lambda x: x[1],
                reverse=True,
            )
            bm25_docs = [doc for doc, score in ranked[: max(k * 2, 8)] if score > 0]

    # 3. Fuse rankings with Reciprocal Rank Fusion (RRF)
    fused_scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    def _doc_key(doc: Document) -> str:
        src = doc.metadata.get("source", "")
        page = doc.metadata.get("page", "")
        return f"{src}|{page}|{doc.page_content[:120]}"

    for rank, doc in enumerate(dense_docs, start=1):
        key = _doc_key(doc)
        doc_map[key] = doc
        fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    for rank, doc in enumerate(bm25_docs, start=1):
        key = _doc_key(doc)
        doc_map[key] = doc
        fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    if not fused_scores:
        return []

    top_keys = sorted(fused_scores, key=lambda key: fused_scores[key], reverse=True)[:k]
    return [doc_map[key] for key in top_keys]


@tool
def rag_search(query: str) -> str:
    """
    Hybrid search (BM25 keyword + pgvector semantic via RRF) over the user's uploaded PDFs.
    Use this whenever the user asks questions about uploaded files, notes, or document content.
    """
    uid = current_user_id.get()
    retrieved_docs = _hybrid_rrf_search(query=query, user_id=uid, k=4)
    if not retrieved_docs:
        return "No relevant passages found in your uploaded documents for that query."

    formatted_chunks = []
    for i, doc in enumerate(retrieved_docs, 1):
        source = os.path.basename(doc.metadata.get("source", "uploaded_doc"))
        raw_page = doc.metadata.get("page", None)
        # PyPDFLoader pages are 0-indexed; display 1-indexed for users
        page = raw_page + 1 if isinstance(raw_page, int) else (raw_page if raw_page is not None else "N/A")
        formatted_chunks.append(
            f"[Chunk {i} | Source: {source}, Page: {page}]\n{doc.page_content}"
        )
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
        "`rag_search` (hybrid BM25 + pgvector search over the user's uploaded PDFs), Tavily web search, "
        "a scientific calculator, real-time weather, and stock prices. "
        "When the user asks to buy or purchase shares of a company, convert the company name to its stock ticker "
        "(e.g., Apple -> AAPL, Google -> GOOGL, Microsoft -> MSFT) and call `purchase_stock(symbol, quantity)`. "
        "When asked about uploaded PDF documents, ALWAYS call `rag_search` first. "
        "When answering using `rag_search` results, add brief inline source citations like `[filename.pdf, p. 2]` "
        "directly after the relevant sentence or bullet."
    )
)

# =========================================================
# 4. BUILD & COMPILE GRAPH WITH SUPABASE POSTGRES PERSISTENCE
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

conn = psycopg.connect(
    RAW_DB_URL,
    autocommit=True,
    prepare_threshold=0,
    row_factory=dict_row,
)
checkpointer = PostgresSaver(conn)
checkpointer.setup()

builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

chatbot = builder.compile(checkpointer=checkpointer)


# =========================================================
# 5. THREAD METADATA (TITLES, OWNERSHIP & DELETION)
# =========================================================
with conn.cursor() as cur:
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS thread_meta (
            thread_id TEXT PRIMARY KEY,
            user_id TEXT,
            title TEXT NOT NULL,
            updated_at TIMESTAMPTZ DEFAULT NOW()
        )
        """
    )
    # Safely migrate existing table if it was created before user_id existed
    cur.execute("ALTER TABLE thread_meta ADD COLUMN IF NOT EXISTS user_id TEXT")


def get_thread_title(thread_id: str) -> str | None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT title FROM thread_meta WHERE thread_id = %s",
            (thread_id,),
        )
        row = cur.fetchone()
        return row["title"] if row else None


def verify_thread_owner(thread_id: str, user_id: str) -> bool:
    """Returns True if the thread belongs to user_id, or doesn't exist yet."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT user_id FROM thread_meta WHERE thread_id = %s",
            (thread_id,),
        )
        row = cur.fetchone()
        if not row:
            return True
        return row["user_id"] == user_id


def save_thread_title(thread_id: str, title: str, user_id: str) -> None:
    clean_title = title.strip().strip('"').strip("'")[:60] or "New Chat"
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO thread_meta (thread_id, user_id, title, updated_at)
            VALUES (%s, %s, %s, NOW())
            ON CONFLICT(thread_id) DO UPDATE SET
                title = EXCLUDED.title,
                updated_at = NOW()
            WHERE thread_meta.user_id = EXCLUDED.user_id
            """,
            (thread_id, user_id, clean_title),
        )


def touch_thread(thread_id: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE thread_meta SET updated_at = NOW() WHERE thread_id = %s",
            (thread_id,),
        )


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


def retrieve_all_threads_with_titles(user_id: str) -> list[dict]:
    """Returns only threads belonging to user_id, ordered newest first."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT thread_id, title, updated_at
            FROM thread_meta
            WHERE user_id = %s
            ORDER BY updated_at DESC
            """,
            (user_id,),
        )
        meta_rows = cur.fetchall()

    return [
        {
            "id": row["thread_id"],
            "title": row["title"],
            "updated_at": row["updated_at"].isoformat() if row["updated_at"] else "",
        }
        for row in meta_rows
    ]


def delete_thread_data(thread_id: str, user_id: str) -> bool:
    """Deletes thread checkpoints and metadata only if owned by user_id."""
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM thread_meta WHERE thread_id = %s AND user_id = %s",
            (thread_id, user_id),
        )
        if cur.rowcount == 0:
            return False
        for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
            cur.execute(f"DELETE FROM {table} WHERE thread_id = %s", (thread_id,))
    return True

