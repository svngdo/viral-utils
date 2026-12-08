from fastapi import FastAPI

from src.exceptions import register_exception_handlers
from src.sources.router import router as sources_router
from src.systems.router import router as systems_router

app = FastAPI()

# Routers
app.include_router(systems_router)
app.include_router(sources_router)

# Global exception handler
register_exception_handlers(app)
