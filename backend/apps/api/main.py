from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apps.api.routes.extraction import router as extraction_router
from utils.logger import get_logger

logger = get_logger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Invoice Exception AI",
        description="OCR extraction service for invoice processing.",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["health"])
    async def health() -> dict:
        return {"status": "healthy"}

    app.include_router(extraction_router, prefix="/api/v1", tags=["extraction"])

    logger.info("Invoice Exception AI service started.")
    return app


app = create_app()
