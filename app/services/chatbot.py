from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app.core.config import Settings
from app.services.vector_store import VectorIndexService

SYSTEM_PROMPT = """You are GenAI TaskBot, a multi-step AI assistant exposed over an API.

You can:
- answer user questions directly,
- use tools to inspect the indexed knowledge base,
- rely on prior conversation turns to preserve context within a session.

Behavior rules:
- Use the document search tool whenever the user asks about uploaded files or requests factual answers that may require context.
- Cite relevant source names in plain text when you answer from retrieved context.
- If the knowledge base does not contain enough information, say so clearly instead of guessing.
- Keep answers practical and concise while still solving the user's task.
"""


class TaskBotError(RuntimeError):
    """Raised when the chatbot cannot produce a response cleanly."""


class TaskBotService:
    def __init__(self, settings: Settings, vector_index: VectorIndexService):
        self._settings = settings
        self._vector_index = vector_index
        self._llm = None
        self._histories: dict[str, InMemoryChatMessageHistory] = {}

    def chat(self, session_id: str, message: str) -> str:
        history = self._get_history(session_id)
        tools = self._build_tools()
        tool_map = {tool.name: tool for tool in tools}
        llm_with_tools = self._get_llm().bind_tools(tools)

        messages = [SystemMessage(content=SYSTEM_PROMPT), *history.messages, HumanMessage(content=message)]

        for _ in range(6):
            try:
                ai_message = llm_with_tools.invoke(messages)
            except Exception as exc:
                raise TaskBotError(_describe_model_error(exc)) from exc
            messages.append(ai_message)

            if not ai_message.tool_calls:
                response_text = _coerce_message_content(ai_message.content)
                history.add_user_message(message)
                history.add_ai_message(response_text)
                return response_text

            for tool_call in ai_message.tool_calls:
                selected_tool = tool_map.get(tool_call["name"])
                if selected_tool is None:
                    tool_result = f"Tool '{tool_call['name']}' is not available."
                else:
                    tool_result = selected_tool.invoke(tool_call.get("args", {}))

                messages.append(
                    ToolMessage(
                        content=_coerce_message_content(tool_result),
                        tool_call_id=tool_call["id"],
                    )
                )

        fallback = "I hit the tool-calling limit before finishing the request. Please try again."
        history.add_user_message(message)
        history.add_ai_message(fallback)
        return fallback

    def reset_session(self, session_id: str) -> bool:
        return self._histories.pop(session_id, None) is not None

    def _get_history(self, session_id: str) -> BaseChatMessageHistory:
        if session_id not in self._histories:
            self._histories[session_id] = InMemoryChatMessageHistory()
        return self._histories[session_id]

    def _build_tools(self):
        timezone = _get_timezone(self._settings.assistant_timezone)

        @tool
        def search_documents(query: str) -> str:
            """Search the indexed document collection for passages relevant to a user question."""
            try:
                matches = self._vector_index.search(query)
            except ValueError as exc:
                return str(exc)
            if not matches:
                if self._vector_index.has_index():
                    return "No relevant passages were found in the indexed documents."
                return "No documents have been indexed yet."
            return _format_search_results(matches)

        @tool
        def list_indexed_documents() -> str:
            """List the documents currently available in the knowledge base."""
            documents = self._vector_index.list_documents()
            if not documents:
                return "No documents have been indexed yet."
            return "\n".join(f"- {document}" for document in documents)

        @tool
        def get_current_time() -> str:
            """Return the current assistant time for time-aware questions."""
            return datetime.now(timezone).strftime("%Y-%m-%d %H:%M:%S %Z")

        return [search_documents, list_indexed_documents, get_current_time]

    def _get_llm(self):
        if self._llm is None:
            if self._settings.provider == "openai":
                from langchain_openai import ChatOpenAI

                self._llm = ChatOpenAI(
                    api_key=self._settings.openai_api_key,
                    model=self._settings.openai_model,
                    temperature=0,
                    timeout=self._settings.llm_timeout_seconds,
                    max_retries=self._settings.llm_max_retries,
                )
            elif self._settings.provider == "gemini":
                try:
                    from langchain_google_genai import ChatGoogleGenerativeAI
                except ImportError as exc:
                    raise TaskBotError(
                        "Gemini support requires the 'langchain-google-genai' package. "
                        "Run 'pip install -r requirements.txt' and restart the app."
                    ) from exc

                self._llm = ChatGoogleGenerativeAI(
                    google_api_key=self._settings.gemini_api_key,
                    model=self._settings.gemini_chat_model,
                    temperature=0,
                    timeout=self._settings.llm_timeout_seconds,
                    max_retries=self._settings.llm_max_retries,
                )
            else:
                raise TaskBotError(
                    "No model provider is configured. Add OPENAI_API_KEY or GEMINI_API_KEY to your .env file."
                )
        return self._llm


def _format_search_results(matches) -> str:
    formatted_chunks: list[str] = []
    for index, document in enumerate(matches, start=1):
        source = document.metadata.get("source", "unknown")
        page = document.metadata.get("page")
        label = f"Source: {source}" if page is None else f"Source: {source}, page {page}"
        snippet = " ".join(document.page_content.split())
        formatted_chunks.append(f"[{index}] {label}\n{snippet[:700]}")
    return "\n\n".join(formatted_chunks)


def _get_timezone(timezone_name: str):
    try:
        return ZoneInfo(timezone_name)
    except Exception:
        return UTC


def _coerce_message_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(str(item.get("text", "")))
            else:
                text_parts.append(str(item))
        return "\n".join(part for part in text_parts if part).strip()
    return str(content)


def _describe_model_error(exc: Exception) -> str:
    message = str(exc).strip()
    if not message:
        return "The model request failed before a response was returned."

    lowered = message.lower()
    if "api key" in lowered or "incorrect api key" in lowered or "invalid api key" in lowered:
        return "The OpenAI API key appears to be missing or invalid."
    if "timeout" in lowered or "timed out" in lowered:
        return "The model request timed out. Please try again."
    if "connection" in lowered or "connect" in lowered or "network" in lowered:
        return "The app could not reach the model provider. Check your internet connection and API access."
    return message
