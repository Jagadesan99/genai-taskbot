from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import Settings, get_settings
from app.services.chatbot import TaskBotService
from app.services.vector_store import VectorIndexService


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = get_settings()
    vector_index = VectorIndexService(settings)
    vector_index.load_existing_index()
    taskbot = TaskBotService(settings, vector_index)

    app.state.settings = settings
    app.state.vector_index = vector_index
    app.state.taskbot = taskbot
    yield


app = FastAPI(
    title="GenAI TaskBot",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)
