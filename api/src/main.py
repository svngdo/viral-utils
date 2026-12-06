from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.core.config import get_settings
from src.core.database import dispose_engine
from src.core.exceptions import register_exception_handlers
from src.sources.router import router as sources_router
from src.systems.router import router as systems_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Everything before `yield` runs once on startup; everything after runs on shutdown.
    yield
    # Dispose pooled async DB connections and aiosqlite threads cleanly on shutdown/reload.
    await dispose_engine()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


# Routers
app.include_router(systems_router)
app.include_router(sources_router)

# Global exception handler
register_exception_handlers(app)
