"""
Resume Text Extractor (advanced, multi-format)
------------------------------------------------
Extracts plain text from resumes in several formats and layouts:

  .pdf   - text-based PDFs (via pdfplumber, with pypdf as a fallback),
           and scanned/image-only PDFs (via OCR fallback)
  .docx  - body text + tables (in true document order) + headers/footers
           + text boxes (common in creative/visual resume templates)
  .doc   - legacy Word format, converted via LibreOffice if available
  .txt   - plain text, with encoding fallback
"""

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Collapse excess blank lines/whitespace left over from extraction."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)      # trailing spaces on a line
    text = re.sub(r"\n{3,}", "\n\n", text)      # 3+ blank lines -> 1
    return text.strip()


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def _extract_pdf_text_pdfplumber(file_path: Path) -> str:
    """
    Primary PDF extractor. pdfplumber generally handles multi-column resume
    layouts and tables more faithfully than pypdf's raw text stream order.
    """
    import pdfplumber
    pages_text = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text:
                pages_text.append(page_text)
    return "\n".join(pages_text).strip()


def _extract_pdf_text_pypdf(file_path: Path) -> str:
    """Fallback PDF extractor -- simpler, but works on some files pdfplumber trips on."""
    from pypdf import PdfReader
    reader = PdfReader(file_path)

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError("This PDF is password-protected and could not be opened.")

    pages_text = [p.extract_text() or "" for p in reader.pages]
    return "\n".join(t for t in pages_text if t).strip()


def _configure_ocr():
    import os
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError("Image/scanned resume support needs pytesseract. Install requirements.txt.") from exc
    command = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
    if not command:
        candidate = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        command = str(candidate) if candidate.exists() else None
    if not command:
        raise RuntimeError("Scanned resumes need Tesseract OCR. Install it or set TESSERACT_CMD to tesseract.exe.")
    pytesseract.pytesseract.tesseract_cmd = command
    return pytesseract


def _ocr_image(image):
    from PIL import ImageOps
    image = ImageOps.exif_transpose(image)
    image = ImageOps.autocontrast(image.convert("L"))
    if image.width < 1400:
        scale = min(3, 1400 / max(1, image.width))
        image = image.resize((int(image.width * scale), int(image.height * scale)))
    try:
        engine = _configure_ocr()
    except RuntimeError:
        import os
        if os.name != "nt":
            raise
        # Windows includes an OCR engine; use it when Tesseract is absent.
        script = Path(__file__).resolve().parent / "scripts" / "windows_ocr.ps1"
        with tempfile.TemporaryDirectory(prefix="resume_ocr_") as folder:
            prepared = Path(folder) / "page.png"
            image.thumbnail((2400, 2400))
            image.convert("RGB").save(prepared)
            result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive",
                "-ExecutionPolicy", "Bypass", "-File", str(script), str(prepared)],
                capture_output=True, encoding="utf-8-sig", timeout=90,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode:
                raise RuntimeError("Windows OCR could not read this image. Install Tesseract OCR or an OCR language pack.")
            return result.stdout.strip()
    return engine.image_to_string(image, timeout=60).strip()


def extract_image_text(file_path):
    from PIL import Image
    with Image.open(file_path) as image:
        text = _ocr_image(image)
    if not text:
        raise ValueError("No readable resume text was found in this image.")
    return normalize_text(text)


def _ocr_pdf_page(file_path, page_number):
    import os
    try:
        import pdf2image
    except ImportError as exc:
        raise RuntimeError("Scanned PDF support needs pdf2image. Install requirements.txt.") from exc
    images = pdf2image.convert_from_path(str(file_path), dpi=220,
        first_page=page_number, last_page=page_number,
        poppler_path=os.getenv("POPPLER_PATH") or None, timeout=60)
    try:
        return "\n".join(_ocr_image(image) for image in images)
    finally:
        for image in images:
            image.close()


def _ocr_pdf(file_path):
    from pypdf import PdfReader
    return "\n".join(_ocr_pdf_page(file_path, i+1) for i in range(len(PdfReader(file_path).pages)))


def extract_pdf_text(file_path):
    from pypdf import PdfReader
    reader = PdfReader(file_path)
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("This PDF is password-protected. Upload an unlocked copy.")
    if len(reader.pages) > 30:
        raise ValueError("Please upload a resume of 30 pages or fewer.")
    parts = []
    for number, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        letters = sum(character.isalpha() for character in text)
        # Evaluate every page; a text cover page must not hide scanned pages.
        if letters < 40 or text.count("\ufffd") > max(3, len(text)//20):
            if not text.strip() and page.get("/Contents") is None:
                continue
            ocr_text = _ocr_pdf_page(file_path, number)
            if len(ocr_text.strip()) > len(text.strip()):
                text = ocr_text
        if text.strip():
            parts.append(text)
    if not parts:
        raise ValueError("No readable text was found in this PDF. Use a clearer scan.")
    return normalize_text("\n\n".join(parts))


# ---------------------------------------------------------------------------
# DOCX extraction
# ---------------------------------------------------------------------------

def _iter_block_items(document: DocxDocument):
    """Yield paragraphs and tables in true document order (body only)."""
    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, document)
        elif child.tag == qn("w:tbl"):
            yield Table(child, document)


def _table_to_text(table: Table) -> List[str]:
    rows_text = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
        if cells:
            rows_text.append(" | ".join(cells))
    return rows_text


def _header_footer_text(document: DocxDocument) -> List[str]:
    """
    Many resumes put a name/contact line in the page header, which a
    body-only extraction would silently drop.
    """
    lines = []
    seen = set()
    for section in document.sections:
        for part in (section.header, section.footer):
            for paragraph in part.paragraphs:
                text = paragraph.text.strip()
                if text and text not in seen:
                    lines.append(text)
                    seen.add(text)
    return lines


def _textbox_text(document: DocxDocument) -> List[str]:
    """
    Many visually-designed resume templates place the entire content --
    or a whole column of it -- inside floating text boxes. python-docx
    doesn't expose these via document.paragraphs at all, so without this
    such a resume would extract as nearly empty. We walk the raw XML for
    <w:txbxContent> blocks and pull out their paragraph text.
    """
    lines = []
    xml = document.element.body.xml
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    for txbx in document.element.body.findall(".//" + qn("w:txbxContent")):
        for p in txbx.findall(qn("w:p")):
            texts = [t.text for t in p.findall(".//" + qn("w:t")) if t.text]
            line = "".join(texts).strip()
            if line:
                lines.append(line)
    return lines


def extract_docx_text(file_path: Path) -> str:
    document = Document(file_path)
    text_parts: List[str] = []

    header_lines = _header_footer_text(document)
    if header_lines:
        text_parts.extend(header_lines)

    for block in _iter_block_items(document):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                text_parts.append(text)
        elif isinstance(block, Table):
            text_parts.extend(_table_to_text(block))

    textbox_lines = _textbox_text(document)
    if textbox_lines:
        text_parts.append("--- Text box content ---")
        text_parts.extend(textbox_lines)

    text = "\n".join(text_parts).strip()
    if not text:
        raise ValueError("No extractable text found in this DOCX file.")

    return normalize_text(text)


# ---------------------------------------------------------------------------
# Legacy .doc extraction (via LibreOffice conversion)
# ---------------------------------------------------------------------------

def extract_doc_text(file_path: Path) -> str:
    if shutil.which("libreoffice") is None:
        raise ValueError(
            "Legacy .doc files require LibreOffice to convert them, and it "
            "isn't available in this environment. Please save the file as "
            ".docx or .pdf and try again."
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        result = subprocess.run(
            [
                "libreoffice", "--headless", "--convert-to", "docx",
                "--outdir", tmp_dir, str(file_path),
            ],
            capture_output=True, text=True, timeout=90,
        )
        converted = Path(tmp_dir) / (file_path.stem + ".docx")
        if not converted.exists():
            raise ValueError(
                f"Could not convert this .doc file (LibreOffice error: {result.stderr.strip()[:200]})."
            )
        return extract_docx_text(converted)


# ---------------------------------------------------------------------------
# Plain text
# ---------------------------------------------------------------------------

def extract_txt_text(file_path: Path) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            text = file_path.read_text(encoding=encoding)
            return normalize_text(text)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError("Could not decode this .txt file with common text encodings.")


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {
    ".pdf": extract_pdf_text,
    ".docx": extract_docx_text,
    ".doc": extract_doc_text,
    ".txt": extract_txt_text,
    ".png": extract_image_text,
    ".jpg": extract_image_text,
    ".jpeg": extract_image_text,
}


def extract_resume_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    extractor = SUPPORTED_EXTENSIONS.get(suffix)

    if extractor is None:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise ValueError(f"Unsupported file type '{suffix}'. Supported types: {supported}.")

    return extractor(file_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract text from a resume (PDF, DOCX, DOC, or TXT).")
    parser.add_argument("file_path", nargs="?", help="Path to the resume file.")
    args = parser.parse_args()

    raw_path = args.file_path or input("Enter the resume file path: ")
    file_path = Path(raw_path.strip().strip('"'))

    if not file_path.exists():
        print(f"\nError: File not found -> {file_path}")
        return

    try:
        resume_text = extract_resume_text(file_path)

        print("\n" + "=" * 40)
        print("RESUME TEXT EXTRACTED")
        print("=" * 40 + "\n")
        print(resume_text)
        print("\n" + "=" * 40)
        print("Extraction completed successfully!")
        print("=" * 40)

    except Exception as e:
        print("\nError:", e)


if __name__ == "__main__":
    main()
