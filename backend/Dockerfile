FROM python:3.11-slim

WORKDIR /app

# System deps for OpenCV headless + EasyOCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV APP_ENV=production
ENV MAX_UPLOAD_MB=10
ENV OCR_LANGUAGES=en
ENV OCR_GPU=false
ENV PDF_DPI=250

EXPOSE 8000

CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
