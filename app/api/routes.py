from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse

from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentsResponse,
    HealthResponse,
    SessionResetResponse,
    UploadResponse,
)
from app.services.chatbot import TaskBotError, TaskBotService
from app.services.document_parser import parse_upload_file
from app.services.vector_store import VectorIndexService

router = APIRouter()


def get_vector_index(request: Request) -> VectorIndexService:
    return request.app.state.vector_index


def get_taskbot(request: Request) -> TaskBotService:
    return request.app.state.taskbot


@router.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(_build_home_page())


@router.get("/health", response_model=HealthResponse)
def health(request: Request, vector_index: VectorIndexService = Depends(get_vector_index)) -> HealthResponse:
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        provider=settings.provider,
        model=settings.active_chat_model,
        embedding_model=settings.active_embedding_model,
        indexed_documents=vector_index.document_count(),
    )


@router.get("/documents", response_model=DocumentsResponse)
def list_documents(vector_index: VectorIndexService = Depends(get_vector_index)) -> DocumentsResponse:
    return DocumentsResponse(
        index_ready=vector_index.has_index(),
        documents=vector_index.list_documents(),
    )


@router.post("/documents/upload", response_model=UploadResponse)
async def upload_documents(
    files: list[UploadFile] = File(...),
    vector_index: VectorIndexService = Depends(get_vector_index),
) -> UploadResponse:
    parsed_documents = []
    batch_name_counts: dict[str, int] = {}

    for upload in files:
        try:
            parsed_file = await parse_upload_file(upload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        original_name = parsed_file.filename
        batch_name_counts[original_name] = batch_name_counts.get(original_name, 0) + 1
        source_name = _build_batch_source_name(original_name, batch_name_counts[original_name])
        for document in parsed_file.documents:
            document.metadata["source"] = source_name

        parsed_documents.extend(parsed_file.documents)

    try:
        result = vector_index.add_documents(parsed_documents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return UploadResponse(
        processed_files=result.processed_files,
        indexed_chunks=result.indexed_chunks,
        indexed_documents=result.indexed_documents,
        total_characters=result.total_characters,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    taskbot: TaskBotService = Depends(get_taskbot),
    vector_index: VectorIndexService = Depends(get_vector_index),
) -> ChatResponse:
    try:
        response = taskbot.chat(payload.session_id, payload.message)
    except TaskBotError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unexpected server error while generating a reply.") from exc

    return ChatResponse(
        session_id=payload.session_id,
        response=response,
        knowledge_base_ready=vector_index.has_index(),
        indexed_documents=vector_index.list_documents(),
    )


@router.delete("/sessions/{session_id}", response_model=SessionResetResponse)
def reset_session(
    session_id: str,
    taskbot: TaskBotService = Depends(get_taskbot),
) -> SessionResetResponse:
    return SessionResetResponse(session_id=session_id, cleared=taskbot.reset_session(session_id))


def _build_batch_source_name(filename: str, occurrence: int) -> str:
    if occurrence == 1:
        return filename

    path = Path(filename)
    return f"{path.stem} ({occurrence}){path.suffix}"


def _build_home_page() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GenAI TaskBot</title>
  <style>
    :root {
      --bg: #f4efe7;
      --panel: rgba(255, 252, 247, 0.92);
      --ink: #1f2937;
      --muted: #6b7280;
      --accent: #0f766e;
      --accent-2: #ea580c;
      --line: rgba(31, 41, 55, 0.12);
      --shadow: 0 18px 40px rgba(15, 23, 42, 0.08);
      --radius: 20px;
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(15, 118, 110, 0.18), transparent 32%),
        radial-gradient(circle at top right, rgba(234, 88, 12, 0.18), transparent 26%),
        linear-gradient(180deg, #fcfaf6 0%, var(--bg) 100%);
      min-height: 100vh;
    }

    .shell {
      max-width: 1120px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }

    .hero {
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 20px;
      margin-bottom: 20px;
    }

    .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      backdrop-filter: blur(12px);
    }

    .hero-copy {
      padding: 28px;
    }

    .eyebrow {
      display: inline-flex;
      padding: 8px 12px;
      border-radius: 999px;
      background: rgba(15, 118, 110, 0.1);
      color: var(--accent);
      font-size: 13px;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      margin-bottom: 16px;
    }

    h1 {
      margin: 0 0 12px;
      font-size: clamp(2.2rem, 4vw, 4rem);
      line-height: 0.95;
      font-weight: 700;
    }

    .lead {
      margin: 0 0 20px;
      color: var(--muted);
      font-size: 1.05rem;
      line-height: 1.6;
    }

    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-top: 20px;
    }

    .button,
    button {
      border: none;
      border-radius: 999px;
      padding: 12px 18px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      transition: transform 0.18s ease, opacity 0.18s ease, box-shadow 0.18s ease;
      box-shadow: 0 10px 24px rgba(15, 118, 110, 0.14);
    }

    .button:hover,
    button:hover {
      transform: translateY(-1px);
    }

    .button-primary,
    button {
      background: linear-gradient(135deg, var(--accent), #115e59);
      color: #fff;
    }

    .button-secondary {
      background: #fff;
      color: var(--ink);
      border: 1px solid var(--line);
      text-decoration: none;
      box-shadow: none;
    }

    .hero-meta {
      padding: 24px;
      display: grid;
      gap: 14px;
      align-content: start;
    }

    .stat {
      padding: 16px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.75);
      border: 1px solid var(--line);
    }

    .stat-label {
      font-size: 0.82rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 6px;
    }

    .stat-value {
      font-size: 1.15rem;
      font-weight: 700;
    }

    .grid {
      display: grid;
      grid-template-columns: 0.9fr 1.1fr;
      gap: 20px;
      align-items: start;
    }

    .section {
      padding: 24px;
    }

    .section h2 {
      margin: 0 0 10px;
      font-size: 1.45rem;
    }

    .section p {
      margin: 0 0 18px;
      color: var(--muted);
      line-height: 1.55;
    }

    input[type="text"],
    textarea,
    input[type="file"] {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 14px 16px;
      font: inherit;
      background: rgba(255, 255, 255, 0.9);
      color: var(--ink);
    }

    textarea {
      min-height: 120px;
      resize: vertical;
    }

    .field {
      margin-bottom: 14px;
    }

    .label {
      display: block;
      margin-bottom: 8px;
      font-weight: 600;
    }

    .stack {
      display: grid;
      gap: 18px;
    }

    .list {
      margin: 0;
      padding-left: 20px;
      color: var(--ink);
    }

    .list li + li {
      margin-top: 8px;
    }

    .chat-log {
      display: grid;
      gap: 12px;
      margin-bottom: 16px;
      max-height: 420px;
      overflow: auto;
      padding-right: 6px;
    }

    .bubble {
      padding: 14px 16px;
      border-radius: 18px;
      line-height: 1.55;
      white-space: pre-wrap;
      border: 1px solid var(--line);
    }

    .bubble-user {
      background: rgba(15, 118, 110, 0.1);
    }

    .bubble-bot {
      background: rgba(255, 255, 255, 0.84);
    }

    .row {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }

    .muted {
      color: var(--muted);
      font-size: 0.92rem;
    }

    .status {
      min-height: 24px;
      margin-top: 12px;
      color: var(--accent-2);
      font-weight: 600;
    }

    .footer-note {
      margin-top: 18px;
      color: var(--muted);
      font-size: 0.92rem;
    }

    @media (max-width: 900px) {
      .hero,
      .grid {
        grid-template-columns: 1fr;
      }

      .shell {
        padding: 20px 14px 32px;
      }
    }
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <article class="card hero-copy">
        <div class="eyebrow">GenAI TaskBot</div>
        <h1>Upload documents.<br />Ask better questions.</h1>
        <p class="lead">
          This browser UI sits on top of your FastAPI app. Upload PDFs, DOCX files, markdown,
          text, or JSON, then chat with a retrieval-augmented assistant that remembers your session.
        </p>
        <div class="actions">
          <a class="button button-secondary" href="/docs" target="_blank" rel="noreferrer">Open API Docs</a>
          <a class="button button-secondary" href="/health" target="_blank" rel="noreferrer">View Health JSON</a>
        </div>
      </article>
      <aside class="card hero-meta">
        <div class="stat">
          <div class="stat-label">Status</div>
          <div class="stat-value" id="healthStatus">Checking...</div>
        </div>
        <div class="stat">
          <div class="stat-label">Indexed documents</div>
          <div class="stat-value" id="docCount">0</div>
        </div>
        <div class="stat">
          <div class="stat-label">Session ID</div>
          <div class="stat-value" id="sessionPreview">Generating...</div>
        </div>
      </aside>
    </section>

    <section class="grid">
      <div class="stack">
        <article class="card section">
          <h2>Upload Knowledge Base</h2>
          <p>Add one or more files to the FAISS-backed document index.</p>
          <form id="uploadForm">
            <div class="field">
              <label class="label" for="fileInput">Choose files</label>
              <input id="fileInput" name="files" type="file" multiple />
            </div>
            <div class="row">
              <button type="submit">Upload Documents</button>
              <span class="muted">Supported: PDF, DOCX, TXT, MD, JSON</span>
            </div>
          </form>
          <div class="status" id="uploadStatus"></div>
        </article>

        <article class="card section">
          <h2>Indexed Documents</h2>
          <p>The assistant uses these files when retrieval is needed.</p>
          <ul class="list" id="documentList">
            <li>No documents indexed yet.</li>
          </ul>
        </article>
      </div>

      <article class="card section">
        <h2>Chat</h2>
        <p>Ask about uploaded documents or use the bot like a general assistant.</p>
        <div class="field">
          <label class="label" for="sessionId">Session ID</label>
          <input id="sessionId" type="text" />
        </div>
        <div class="chat-log" id="chatLog">
          <div class="bubble bubble-bot">Ready when you are. Upload docs first if you want grounded answers.</div>
        </div>
        <form id="chatForm">
          <div class="field">
            <label class="label" for="message">Your message</label>
            <textarea id="message" placeholder="Example: Summarize the uploaded policy and list the deadlines."></textarea>
          </div>
          <div class="row">
            <button type="submit">Send Message</button>
            <button type="button" id="resetSession">Reset Session</button>
          </div>
        </form>
        <div class="status" id="chatStatus"></div>
        <div class="footer-note">If you prefer raw endpoints, the OpenAPI UI is available at <code>/docs</code>.</div>
      </article>
    </section>
  </main>

  <script>
    const REQUEST_TIMEOUT_MS = 60000;
    const sessionInput = document.getElementById("sessionId");
    const sessionPreview = document.getElementById("sessionPreview");
    const uploadStatus = document.getElementById("uploadStatus");
    const chatStatus = document.getElementById("chatStatus");
    const healthStatus = document.getElementById("healthStatus");
    const docCount = document.getElementById("docCount");
    const documentList = document.getElementById("documentList");
    const chatLog = document.getElementById("chatLog");

    const initialSessionId = (window.crypto && crypto.randomUUID)
      ? crypto.randomUUID()
      : "session-" + Math.random().toString(36).slice(2, 10);

    sessionInput.value = initialSessionId;
    sessionPreview.textContent = initialSessionId.slice(0, 8) + "...";

    sessionInput.addEventListener("input", () => {
      const value = sessionInput.value.trim();
      sessionPreview.textContent = value ? value.slice(0, 16) : "Not set";
    });

    function addBubble(text, kind) {
      const bubble = document.createElement("div");
      bubble.className = "bubble " + (kind === "user" ? "bubble-user" : "bubble-bot");
      bubble.textContent = text;
      chatLog.appendChild(bubble);
      chatLog.scrollTop = chatLog.scrollHeight;
    }

    async function parseResponse(response) {
      const text = await response.text();
      if (!text) {
        return {};
      }

      try {
        return JSON.parse(text);
      } catch {
        return { detail: text };
      }
    }

    async function fetchWithTimeout(url, options = {}) {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

      try {
        return await fetch(url, { ...options, signal: controller.signal });
      } finally {
        clearTimeout(timeoutId);
      }
    }

    async function refreshHealth() {
      const response = await fetchWithTimeout("/health");
      const data = await parseResponse(response);
      const provider = data.provider || "unknown";
      healthStatus.textContent = data.status + " | " + provider + " | " + data.model;
    }

    async function refreshDocuments() {
      const response = await fetchWithTimeout("/documents");
      const data = await parseResponse(response);
      const documents = Array.isArray(data.documents) ? data.documents : [];

      docCount.textContent = String(documents.length);
      documentList.innerHTML = "";

      if (!documents.length) {
        const empty = document.createElement("li");
        empty.textContent = "No documents indexed yet.";
        documentList.appendChild(empty);
        return;
      }

      for (const name of documents) {
        const item = document.createElement("li");
        item.textContent = name;
        documentList.appendChild(item);
      }
    }

    document.getElementById("uploadForm").addEventListener("submit", async (event) => {
      event.preventDefault();
      uploadStatus.textContent = "";

      const fileInput = document.getElementById("fileInput");
      if (!fileInput.files.length) {
        uploadStatus.textContent = "Choose at least one file to upload.";
        return;
      }

      const formData = new FormData();
      for (const file of fileInput.files) {
        formData.append("files", file);
      }

      uploadStatus.textContent = "Uploading and indexing...";

      try {
        const response = await fetchWithTimeout("/documents/upload", {
          method: "POST",
          body: formData
        });

        const data = await parseResponse(response);
        if (!response.ok) {
          uploadStatus.textContent = data.detail || "Upload failed.";
          return;
        }

        uploadStatus.textContent = "Indexed " + data.processed_files + " file(s) into " + data.indexed_chunks + " chunk(s).";
        fileInput.value = "";
        await refreshDocuments();
      } catch (error) {
        uploadStatus.textContent = error.name === "AbortError"
          ? "Upload timed out. Please try a smaller file or retry."
          : "Upload failed. Check the server logs and try again.";
      }
    });

    document.getElementById("chatForm").addEventListener("submit", async (event) => {
      event.preventDefault();
      chatStatus.textContent = "";

      const sessionId = sessionInput.value.trim();
      const messageBox = document.getElementById("message");
      const message = messageBox.value.trim();

      if (!sessionId) {
        chatStatus.textContent = "Session ID is required.";
        return;
      }

      if (!message) {
        chatStatus.textContent = "Enter a message first.";
        return;
      }

      addBubble(message, "user");
      messageBox.value = "";
      chatStatus.textContent = "Thinking...";

      try {
        const response = await fetchWithTimeout("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: sessionId, message })
        });

        const data = await parseResponse(response);
        if (!response.ok) {
          const detail = data.detail || "Chat request failed.";
          chatStatus.textContent = detail;
          addBubble("The request failed: " + detail, "bot");
          return;
        }

        addBubble(data.response || "The assistant returned an empty response.", "bot");
        chatStatus.textContent = data.knowledge_base_ready
          ? "Response grounded with indexed documents when needed."
          : "Response generated without uploaded documents yet.";
        await refreshDocuments();
      } catch (error) {
        const detail = error.name === "AbortError"
          ? "The request timed out while waiting for the model."
          : "The chat request failed before the server returned a response.";
        chatStatus.textContent = detail;
        addBubble(detail, "bot");
      }
    });

    document.getElementById("resetSession").addEventListener("click", async () => {
      chatStatus.textContent = "";
      const sessionId = sessionInput.value.trim();
      if (!sessionId) {
        chatStatus.textContent = "Session ID is required.";
        return;
      }

      try {
        const response = await fetchWithTimeout("/sessions/" + encodeURIComponent(sessionId), {
          method: "DELETE"
        });

        const data = await parseResponse(response);
        chatStatus.textContent = data.cleared
          ? "Session memory cleared."
          : "No stored session was found to clear.";
        chatLog.innerHTML = '<div class="bubble bubble-bot">Session reset. Start a new thread whenever you are ready.</div>';
      } catch {
        chatStatus.textContent = "Unable to reset the session right now.";
      }
    });

    Promise.all([refreshHealth(), refreshDocuments()]).catch(() => {
      healthStatus.textContent = "Unable to load service status.";
    });
  </script>
</body>
</html>"""
