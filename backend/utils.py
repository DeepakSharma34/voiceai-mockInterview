"""
Resume parsing utilities.

main.py's /api/start-interview endpoint expects resume_text as a plain
string — it never receives a file. This module is what turns an uploaded
PDF into that plain text, via a separate upload endpoint (see main.py's
new /api/parse-resume route).
"""

import io
import pdfplumber


class ResumeParsingError(Exception):
    """Raised when a resume PDF can't be read or contains no extractable text."""


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract plain text from an uploaded PDF resume.

    Args:
        file_bytes: raw bytes of the uploaded PDF file.

    Returns:
        The extracted text, with pages joined by double newlines.

    Raises:
        ResumeParsingError: if the file can't be opened as a PDF, or no
        text could be extracted (e.g. a scanned/image-only resume with no
        OCR layer — this simple extractor doesn't do OCR).
    """
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages_text = []
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages_text.append(page_text.strip())
    except Exception as error:
        raise ResumeParsingError(f"Could not open or read the PDF: {error}") from error

    full_text = "\n\n".join(pages_text).strip()

    if not full_text:
        raise ResumeParsingError(
            "No text could be extracted from this PDF. It may be a scanned "
            "image without a text layer — try a PDF exported directly from "
            "Word/Google Docs instead of a scanned copy."
        )

    return full_text


def clean_resume_text(text: str, max_chars: int = 8000) -> str:
    """
    Light cleanup + truncation before sending resume text to the LLM.

    Truncates overly long resumes so we don't blow past context limits or
    waste tokens on repeated whitespace/page-break artifacts from PDF
    extraction.
    """
    # Collapse repeated blank lines left over from PDF page breaks.
    lines = [line.strip() for line in text.splitlines()]
    cleaned_lines = []
    blank_run = 0
    for line in lines:
        if line == "":
            blank_run += 1
            if blank_run > 1:
                continue
        else:
            blank_run = 0
        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines).strip()

    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "\n\n[resume truncated for length]"

    return cleaned