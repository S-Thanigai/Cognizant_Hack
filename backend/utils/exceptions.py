class InvoiceAIError(Exception):
    """Base error for the invoice-exception-ai service."""


class UnsupportedFileTypeError(InvoiceAIError):
    def __init__(self, filename: str) -> None:
        super().__init__(f"Unsupported file type: {filename}")


class FileTooLargeError(InvoiceAIError):
    def __init__(self, size_bytes: int, max_bytes: int) -> None:
        super().__init__(
            f"File size {size_bytes} bytes exceeds limit of {max_bytes} bytes"
        )


class DocumentLoadError(InvoiceAIError):
    def __init__(self, detail: str) -> None:
        super().__init__(f"Failed to load document: {detail}")


class PreprocessingError(InvoiceAIError):
    def __init__(self, detail: str) -> None:
        super().__init__(f"Preprocessing failed: {detail}")


class OCRError(InvoiceAIError):
    def __init__(self, detail: str) -> None:
        super().__init__(f"OCR failed: {detail}")
