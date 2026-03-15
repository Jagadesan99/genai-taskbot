# GenAI TaskBot

GenAI TaskBot is a FastAPI service that combines LangChain, FAISS, and either OpenAI or Gemini models to deliver a conversational assistant with tool use, session memory, and retrieval-augmented generation over uploaded documents.

## What it does

- Accepts `.pdf`, `.docx`, `.txt`, `.md`, and `.json` uploads
- Parses and chunks documents before indexing them in a local FAISS vector store
- Uses OpenAI or Gemini embeddings for retrieval and a LangChain-based tool-calling loop for chat
- Preserves conversation history per `session_id`
- Ships with Docker and `docker-compose` for straightforward deployment

## Project structure

```text
app/
  api/routes.py               # FastAPI endpoints
  core/config.py              # Environment-driven settings
  models/schemas.py           # Request and response models
  services/chatbot.py         # LangChain agent, tools, and memory
  services/document_parser.py # PDF, DOCX, JSON, and text parsing
  services/vector_store.py    # FAISS indexing and retrieval
```

## Environment

Create a `.env` file from `.env.example` and provide either OpenAI or Gemini credentials:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
GEMINI_API_KEY=your_gemini_api_key
GEMINI_CHAT_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=models/embedding-001
VECTOR_STORE_PATH=data/index
CHUNK_SIZE=900
CHUNK_OVERLAP=150
RETRIEVAL_K=4
ASSISTANT_TIMEZONE=Asia/Kolkata
LLM_TIMEOUT_SECONDS=45
LLM_MAX_RETRIES=1
```

If both providers are present, the app currently prefers OpenAI. If only `GEMINI_*` values are present, it will use Gemini automatically.

## Python version

Use Python `3.11` to `3.13` for local development. The bundled Docker image already uses Python `3.11`, which avoids current compatibility issues in parts of the LangChain ecosystem on Python `3.14+`.

## Run locally

1. Install Python dependencies:

```powershell
pip install -r requirements.txt
```

2. Start the API:

```powershell
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`.

Open `http://localhost:8000/` in your browser for the built-in web UI, or use `http://localhost:8000/docs` for the FastAPI Swagger docs.

## Run with Docker

```powershell
docker compose up --build
```

## API endpoints

### Health check

```http
GET /health
```

### List indexed documents

```http
GET /documents
```

### Upload documents

```http
POST /documents/upload
Content-Type: multipart/form-data
```

Example:

```powershell
curl.exe -X POST "http://localhost:8000/documents/upload" `
  -F "files=@C:\path\to\guide.pdf" `
  -F "files=@C:\path\to\notes.txt"
```

### Chat with the assistant

```http
POST /chat
Content-Type: application/json
```

Example:

```json
{
  "session_id": "demo-session",
  "message": "Summarize the uploaded documents and tell me the deadlines."
}
```

### Reset a chat session

```http
DELETE /sessions/{session_id}
```

## Implementation notes

- The agent uses tools for document search, indexed-document listing, and time lookups.
- Retrieval uses FAISS similarity search against locally persisted embeddings.
- Conversation memory is stored in-process by `session_id`. For production, swap this with Redis or a database-backed message history.
- Re-uploading a document with the same filename keeps both copies by assigning a unique source name.
- The health endpoint and home page show the active provider and selected model.

## Production considerations

- Add authentication before exposing the API publicly.
- Persist session memory outside the process if you need horizontal scaling.
- Add background ingestion for large files and better observability around token usage and latency.
