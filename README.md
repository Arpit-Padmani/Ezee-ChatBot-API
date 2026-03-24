# EzeeChatBot API (RAG-Based AI Chat System)

A production-ready **Retrieval-Augmented Generation (RAG)** backend built with FastAPI.
This system allows users to upload content (text or URL), converts it into embeddings, stores it in a vector database, and enables grounded AI chat responses.

---

## ✨ Features

* 📥 Upload raw text or URL content
* 🌐 Intelligent web scraping (HTML → clean text)
* 🧠 Semantic chunking (context-aware splitting)
* 🔎 Vector search using ChromaDB
* 💬 Context-aware chatbot (RAG)
* ⚡ Streaming responses (real-time)
* 📊 Bot analytics & stats tracking
* ❌ Anti-hallucination system (strict grounding)

---

## 🏗️ Architecture

```
User Input
   ↓
Text Extraction (Raw / JSON / URL)
   ↓
Cleaning & Preprocessing
   ↓
Semantic Chunking
   ↓
Embeddings Generation
   ↓
ChromaDB (Vector Storage)
   ↓
Query (Top-K Retrieval)
   ↓
LLM (Gemini)
   ↓
Streaming Response
   ↓
Stats Tracking
```

---

## 📦 Tech Stack

* **Backend**: FastAPI
* **Vector DB**: ChromaDB (Cloud / Local)
* **Embeddings**: SentenceTransformers (`all-MiniLM-L6-v2`)
* **LLM**: Gemini (Google GenAI)
* **Scraping**: BeautifulSoup + httpx
* **Chunking**: SemanticChunker
* **Storage**: JSON-based bot registry

---

## ⚙️ Installation

```bash
pip install fastapi uvicorn chromadb sentence-transformers \
httpx beautifulsoup4 langchain langchain-experimental \
langchain-huggingface google-generativeai
```

---

## 🔐 Environment Variables

Create a `.env` file:

```env
CHROMA_API_KEY=your_key
CHROMA_TENANT=your_tenant
CHROMA_DATABASE=your_db

GEMINI_API_KEY=your_key
BOT_REGISTRY_PATH=./bot_registry.json
```

---

## ▶️ Run Server

```bash
uvicorn Upload:app --reload
```

Open:
👉 http://127.0.0.1:8000/docs

---

## 📥 API Endpoints

### 🔹 Upload Data

**POST `/upload`**

Accepts:

* Raw text
* JSON `{ "text": "..." }`
* URL

#### Example Request

```json
{
  "text": "Artificial Intelligence is..."
}
```

#### Response

```json
{
  "message": "Data uploaded",
  "bot_id": "abc123",
  "total_chunks": 12
}
```

---

### 🔹 Chat with Bot

**POST `/chat`**

#### Request

```json
{
  "bot_id": "abc123",
  "user_message": "What is AI?",
  "conversation_history": []
}
```

#### Response

* Streaming text response (SSE)

---

### 🔹 Get Documents

**GET `/documents/{bot_id}`**

Returns stored chunks.

---

### 🔹 Get Bot Stats

**GET `/stats/{bot_id}`**

#### Response

```json
{
  "bot_id": "abc123",
  "total_messages": 10,
  "avg_latency_ms": 120.5,
  "estimated_cost_usd": 0.002,
  "unanswered_questions": 2,
  "chunks_in_knowledge_base": 12
}
```

---

## 🧠 RAG Design Highlights

* Uses **semantic chunking** instead of naive splitting
* Retrieves **top-k relevant context**
* Enforces **strict grounding**:

  > If answer not found → returns fallback message

---

## 🚨 Error Handling

* Handles invalid JSON input
* Handles blocked URLs (403 fallback)
* Supports raw text fallback
* Prevents hallucinated responses

---

## 📊 Metrics Tracked

* Total messages
* Average latency
* Token usage (estimated)
* Cost estimation
* Unanswered queries
* Knowledge base size

---

## 🔥 Future Improvements

* 📄 PDF / DOCX upload support
* ⚡ Redis caching
* 🧠 Reranking (better retrieval)
* 👥 Multi-user support
* 👍 Feedback system

---

## 💡 Usage Example

1. Upload content → get `bot_id`
2. Use `/chat` with `bot_id`
3. Get analytics via `/stats`

---

## 👨‍💻 Author

**Arpit Padmai**
AI/ML Enthusiast | RAG Systems | LLM Applications

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!
