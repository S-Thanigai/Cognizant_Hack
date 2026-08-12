# invoice-exception-ai — Milestone 1: OCR Extraction Service

## Quick Start

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy env file
copy .env.example .env

# 4. Run tests
pytest

# 5. Start the API
uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | /health | Health check |
| POST | /api/v1/extract | Upload invoice/receipt for OCR |

## Configuration

All settings via environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `APP_ENV` | `development` | Environment name |
| `MAX_UPLOAD_MB` | `10` | Upload size limit |
| `OCR_LANGUAGES` | `en` | Comma-separated EasyOCR language codes |
| `OCR_GPU` | `false` | Enable GPU for EasyOCR |
| `PDF_DPI` | `250` | PDF render resolution |



- `.jpg` / `.jpeg`
- `.png`
- `.pdf` (multi-page)
- `.pdf` (multi-page) #new change
