from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, File
from fastapi.responses import JSONResponse

from agents.extraction_agent.agent import ExtractionAgent
from agents.extraction_agent.schemas import ExtractionResponse, StructuredExtractionResponse
from apps.api.dependencies import get_extraction_agent
from config.settings import settings
from utils.exceptions import (
    DocumentLoadError,
    FileTooLargeError,
    OCRError,
    PreprocessingError,
    UnsupportedFileTypeError,
)
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()

CONTENT_TYPE_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".pdf": "application/pdf",
}


# ---------------------------------------------------------------------------
# Existing raw-OCR endpoint (Milestone 1 – unchanged)
# ---------------------------------------------------------------------------

@router.post("/extract", response_model=ExtractionResponse)
async def extract(
    file: UploadFile = File(...),
    agent: ExtractionAgent = Depends(get_extraction_agent),
) -> ExtractionResponse:
    data = await file.read()
    filename = file.filename or "upload"
    content_type = file.content_type or _infer_content_type(filename)

    logger.info("Received upload filename='%s' size=%d", filename, len(data))

    try:
        result = agent.run(
            data=data,
            filename=filename,
            content_type=content_type,
            max_upload_bytes=settings.max_upload_bytes,
            pdf_dpi=settings.pdf_dpi,
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc))
    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except DocumentLoadError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except PreprocessingError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except OCRError as exc:
        logger.error("OCR error: %s", exc)
        raise HTTPException(status_code=500, detail="OCR processing failed.")

    return result


# ---------------------------------------------------------------------------
# Milestone 2 – structured extraction endpoint
# ---------------------------------------------------------------------------

@router.post("/extract/structured", response_model=StructuredExtractionResponse)
async def extract_structured(
    file: UploadFile = File(...),
    debug: bool = Query(default=False, description="Include raw OCR pages in response"),
    agent: ExtractionAgent = Depends(get_extraction_agent),
) -> StructuredExtractionResponse:
    """
    Upload an invoice image or PDF and receive a structured JSON response
    with extracted fields, validation warnings, and confidence scores.
    """
    data = await file.read()
    filename = file.filename or "upload"
    content_type = file.content_type or _infer_content_type(filename)

    logger.info(
        "Structured extraction: filename='%s' size=%d debug=%s",
        filename, len(data), debug,
    )

    try:
        result = agent.run_structured(
            data=data,
            filename=filename,
            content_type=content_type,
            max_upload_bytes=settings.max_upload_bytes,
            pdf_dpi=settings.pdf_dpi,
            debug=debug,
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc))
    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except DocumentLoadError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except PreprocessingError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except OCRError as exc:
        logger.error("OCR error: %s", exc)
        raise HTTPException(status_code=500, detail="OCR processing failed.")

    return result


def _infer_content_type(filename: str) -> str:
    import os
    ext = os.path.splitext(filename.lower())[1]
    return CONTENT_TYPE_MAP.get(ext, "application/octet-stream")
