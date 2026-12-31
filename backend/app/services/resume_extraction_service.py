from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from fastapi import HTTPException, status
import pymupdf


def extract_text_from_pdf(file_path: Path) -> str:
    """Extract readable text from a PDF file using PyMuPDF."""
    try:
        with pymupdf.open(file_path) as doc:
            if doc.is_encrypted:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Password-protected PDF files are not supported.",
                )
            pages_text = [
                page.get_text("text").strip()
                for page in doc
                if page.get_text("text").strip()
            ]
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to read or parse the uploaded PDF file.",
        ) from exc

    extracted = "\n\n".join(pages_text).strip()
    if not extracted:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "No readable text found in the PDF file. "
                "Scanned image-only PDFs are not supported."
            ),
        )
    return extracted


def extract_text_from_docx(file_path: Path) -> str:
    """Extract readable text from paragraphs and tables in a DOCX file."""
    try:
        document = Document(str(file_path))
    except (PackageNotFoundError, BadZipFile, ValueError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to read or parse the uploaded DOCX file.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to read or parse the uploaded DOCX file.",
        ) from exc

    chunks: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            chunks.append(text)

    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                chunks.append(" | ".join(row_cells))

    extracted = "\n".join(chunks).strip()
    if not extracted:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The uploaded DOCX document contains no readable text.",
        )
    return extracted


def extract_resume_text(file_path: Path, extension: str) -> str:
    """Extract text from a validated resume file based on its extension."""
    normalized_ext = extension.lower()
    if normalized_ext == ".pdf":
        return extract_text_from_pdf(file_path)
    if normalized_ext == ".docx":
        return extract_text_from_docx(file_path)

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unsupported resume file format. Only PDF and DOCX are supported.",
    )
