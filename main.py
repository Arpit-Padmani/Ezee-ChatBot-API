import time
import uuid
import chromadb
import json
import re
import os
import httpx
from io import BytesIO
from bs4 import BeautifulSoup
from typing import Tuple
from fastapi import FastAPI, HTTPException, Depends,Request
from chromadb.api import ClientAPI
from chromadb.utils import embedding_functions
from pydantic import BaseModel
from unstructured.partition.auto import partition
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
import google.generativeai as genai
from fastapi.responses import StreamingResponse


app = FastAPI()

_client: ClientAPI | None = None

db = {}

embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://www.google.com/",
    "Connection": "keep-alive"
}

BOILERPLATE_TAGS = [
    "script", "style", "nav", "header", "footer",
    "aside", "form", "button", "noscript", "iframe",
    "svg", "img", "figure", "figcaption",
]

async def fetch_text_from_url(url: str, timeout: int = 15) -> Tuple[str, str]:
    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout,http2=True) as client:
        response = await client.get(url, headers=HEADERS)
        response.raise_for_status()

    content_type = response.headers.get("content-type", "")

    if "text/html" in content_type:
        text = _extract_html(response.text)
    elif "text/plain" in content_type or "application/json" in content_type:
        text = response.text
        print(text)
    else:
        raise ValueError(
            f"Unsupported content-type '{content_type}'. "
            "Only HTML and plain-text URLs are supported."
        )

    if not text.strip():
        raise ValueError("Fetched page returned empty content after parsing.")

    return text, str(response.url)

def _extract_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(BOILERPLATE_TAGS):
        tag.decompose()

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id=re.compile(r"(content|main|body)", re.I))
        or soup.find(class_=re.compile(r"(content|main|article)", re.I))
        or soup.body
        or soup
    )

    raw_lines = main.get_text(separator="\n").splitlines()

    cleaned = []
    prev_blank = False
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            if not prev_blank:
                cleaned.append("")
            prev_blank = True
        else:
            cleaned.append(stripped)
            prev_blank = False

    return "\n".join(cleaned).strip()

def clean_text(text: str) -> str:
    """
    Light normalisation for raw pasted text:
      • Collapse 3+ consecutive newlines → 2 (paragraph boundary)
      • Collapse multiple spaces → single space
      • Strip leading/trailing whitespace
    """
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()

def get_chroma_client() -> ClientAPI:
    global _client
    if _client is None:
        _client = chromadb.CloudClient(
            api_key=os.getenv("CHROMA_API_KEY"),
            tenant=os.getenv("CHROMA_TENANT"),
            database=os.getenv("CHROMA_DATABASE")
        )
    return _client

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    bot_id: str
    user_message: str
    conversation_history: list[ChatMessage] = []
    
def get_intelligent_chunks(text: str) -> list[str]:
    semantic_chunker = SemanticChunker(
        embeddings_model,
        breakpoint_threshold_type="percentile"
    )
    docs = semantic_chunker.create_documents([text])

    return [doc.page_content for doc in docs]

def is_url(text: str) -> bool:
    url_pattern = re.compile(
        r'^(https?:\/\/)?' 
        r'([\w.-]+)\.([a-z]{2,})'  
        r'(\/\S*)?$',
        re.IGNORECASE
    )
    return bool(url_pattern.match(text.strip()))

def extract_text_from_body(body) -> str:
    """
    Universal extractor:
    - Raw text
    - HTML string
    - JSON string
    - Bytes
    """

    # 1. Handle None
    if not body:
        return ""

    # 2. Convert bytes → string
    if isinstance(body, bytes):
        body = body.decode("utf-8", errors="ignore")

    # 3. Convert everything to string
    text = str(body)

    # 4. Try JSON extraction
    try:
        parsed = json.loads(text)

        # If JSON → extract all values recursively
        def extract_values(obj):
            if isinstance(obj, dict):
                return " ".join(extract_values(v) for v in obj.values())
            elif isinstance(obj, list):
                return " ".join(extract_values(i) for i in obj)
            else:
                return str(obj)

        return extract_values(parsed)

    except Exception:
        pass

    # 5. Try HTML extraction
    if "<html" in text.lower() or "<body" in text.lower():
        soup = BeautifulSoup(text, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        return soup.get_text(separator="\n").strip()

    # 6. Default → return as-is
    return text

class UploadRequest(BaseModel):
    text: str

def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\t", " ")
    return text.strip()
   
@app.post("/upload")
async def upload_data(request: Request, client: ClientAPI = Depends(get_chroma_client)):
    raw_body = await request.body()
    decoded_text = raw_body.decode("utf-8")
    try:
        data = json.loads(decoded_text)
        text_to_process = data.get("text", decoded_text)
    except json.JSONDecodeError:
        text_to_process = decoded_text

    extracted_text = extract_text_from_body(text_to_process)

    if is_url(extracted_text):
        try:
            extracted_text, _ = await fetch_text_from_url(extracted_text)
        except Exception as e:
            return {"error": f"URL fetch failed: {str(e)}"}

    final_text = extracted_text
    raw_text = final_text

    chunks = get_intelligent_chunks(raw_text)
    bot_id = str(uuid.uuid4())    
    
    source_name = text_to_process if is_url(text_to_process) else "Raw Text Upload"
    
    collection = client.create_collection(
        name=bot_id,
        embedding_function=embedding_function 
    )
    
    collection.add(
        documents=chunks,
        ids=[f"{bot_id}_{i}" for i in range(len(chunks))]
    )
    
    collection.add(
        documents=["This document holds the bot statistics."],
        metadatas=[{
            "source_name": source_name[:50],
            "chunks_stored": len(chunks),
            "total_messages": 0,
            "total_latency_ms": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "unanswered_questions": 0
        }],
        ids=["STATS_DOC"] 
    )

    return {
        "message": "Data uploaded and stored in vector DB",
        "bot_id": bot_id,
        "total_chunks": len(chunks)
    }
    
@app.post("/chat")
async def chat_with_bot(request: ChatRequest, chroma_client: ClientAPI = Depends(get_chroma_client)):
    try:
        collection = chroma_client.get_collection(
            name=request.bot_id,
            embedding_function=embedding_function
        )
    except Exception:
        raise HTTPException(status_code=404, detail="Bot ID not found. Please upload a document first.")

    results = collection.query(
        query_texts=[request.user_message],
        n_results=5  
    )

    retrieved_chunks = results["documents"][0] if results["documents"] else []
    context_text = "\n\n---\n\n".join(retrieved_chunks)

    system_prompt = f"""
    You are EzeeChatBot, a helpful and precise assistant. 
    You must answer the user's question based ONLY on the provided context below.
    
    CRITICAL INSTRUCTIONS:
    - If the answer is not contained within the context, explicitly say: "I cannot find the answer in my uploaded knowledge base."
    - DO NOT fabricate, guess, or bring in outside knowledge.
    - Keep your answers concise and directly related to the question.
    
    CONTEXT:
    {context_text}
    """

    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=system_prompt,
        generation_config=genai.GenerationConfig(
            temperature=0.0 
        )
    )

    formatted_history = []
    for msg in request.conversation_history:
        gemini_role = "model" if msg.role == "assistant" else "user"
        formatted_history.append({"role": gemini_role, "parts": [msg.content]})
        
    formatted_history.append({"role": "user", "parts": [request.user_message]})

    async def stream_generator():
        try:
            start_time = time.time()
            full_response_text = ""
            response = await model.generate_content_async(
                formatted_history,
                stream=True
            )
            async for chunk in response:
                if chunk.text:
                    full_response_text += chunk.text
                    yield chunk.text
        except Exception as e:
            yield f"\n[Error generating response: {str(e)}]"

        finally:
            end_time = time.time()
            latency_ms = (end_time - start_time) * 1000
            
            try:
                stats_data = collection.get(ids=["STATS_DOC"])
                
                if stats_data and stats_data["metadatas"]:
                    current_stats = stats_data["metadatas"][0]
                    
                    input_chars = sum(len(m["parts"][0]) for m in formatted_history) + len(system_prompt)
                    input_tokens = input_chars // 4
                    output_tokens = len(full_response_text) // 4
                    
                    was_unanswered = 1 if "I cannot find the answer" in full_response_text else 0
                    
                    updated_stats = {
                        "source_name": current_stats["source_name"],
                        "chunks_stored": current_stats["chunks_stored"],
                        "total_messages": current_stats["total_messages"] + 1,
                        "total_latency_ms": current_stats["total_latency_ms"] + latency_ms,
                        "total_input_tokens": current_stats["total_input_tokens"] + input_tokens,
                        "total_output_tokens": current_stats["total_output_tokens"] + output_tokens,
                        "unanswered_questions": current_stats["unanswered_questions"] + was_unanswered
                    }
                    
                    collection.update(
                        ids=["STATS_DOC"],
                        metadatas=[updated_stats]
                    )
            except Exception as e:
                print(f"Failed to update stats in ChromaDB: {e}")

    return StreamingResponse(stream_generator(), media_type="text/event-stream")

@app.get("/stats/{bot_id}")
def get_bot_stats(bot_id: str, client: ClientAPI = Depends(get_chroma_client)):
    try:
        collection = client.get_collection(name=bot_id)
        stats_data = collection.get(ids=["STATS_DOC"])
        
        if not stats_data or not stats_data["metadatas"]:
            raise HTTPException(status_code=404, detail="Stats document not found in collection.")
            
        bot_stats = stats_data["metadatas"][0]
        
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Bot ID not found or error retrieving stats: {str(e)}")

    total_msgs = bot_stats["total_messages"]
    avg_latency = (bot_stats["total_latency_ms"] / total_msgs) if total_msgs > 0 else 0.0
    
    input_cost = (bot_stats["total_input_tokens"] / 1_000_000) * 0.075
    output_cost = (bot_stats["total_output_tokens"] / 1_000_000) * 0.30
    total_cost_usd = input_cost + output_cost

    return {
        "bot_id": bot_id,
        "source_name": bot_stats["source_name"],
        "total_messages": total_msgs,
        "avg_latency_ms": round(avg_latency, 2),
        "estimated_cost_usd": round(total_cost_usd, 6),
        "unanswered_questions": bot_stats["unanswered_questions"],
        "chunks_in_knowledge_base": bot_stats["chunks_stored"]
    }

