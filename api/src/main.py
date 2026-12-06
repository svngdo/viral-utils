from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.core.database import engine
from src.core.exceptions import register_exception_handlers
from src.sources.router import router as sources_router
from src.systems.router import router as systems_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Everything before `yield` runs once on startup; everything after runs on shutdown.
    yield
    # Dispose pooled async DB connections and aiosqlite threads cleanly on shutdown/reload.
    await engine.dispose()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(systems_router)
app.include_router(sources_router)

# Global exception handler
register_exception_handlers(app)
