"""Offline PDF extraction with exact page-local provenance. No OCR or models."""
from __future__ import annotations

from pathlib import Path

from harness.ingestion.chunker import chunk_text
from harness.ingestion.loaders import Document
from harness.orchestrator.pdf_evidence import PDFEvidenceStore, digest, seal

PARSER_VERSION = "medical-pdf-1"


def _extract_page(page) -> dict:
    text = page.get_text("text", sort=False)
    blocks = []
    cursor = 0
    warnings = []
    for block in page.get_text("blocks", sort=False):
        if block[6] != 0:
            continue
        start = text.find(block[4], cursor)
        end = start + len(block[4]) if start >= 0 else None
        blocks.append({"bbox": list(block[:4]), "start_char": start if start >= 0 else None,
                       "end_char": end})
        if start >= 0:
            cursor = end
        else:
            warnings.append("BLOCK_OFFSET_UNAVAILABLE")
    for i, left in enumerate(blocks):
        a = left["bbox"]
        for right in blocks[i + 1:]:
            b = right["bbox"]
            if (a[2] < b[0] or b[2] < a[0]) and min(a[3], b[3]) > max(a[1], b[1]):
                warnings.append("READING_ORDER_UNCERTAIN")
    if text.strip():
        status = "uncertain" if warnings else "parsed"
    elif page.get_images(full=True):
        status = "suspected_scan"
    elif page.get_drawings():
        status = "no_text"
    else:
        status = "blank"
    return {"text": text, "text_hash": digest(text), "status": status,
            "blocks": blocks, "warnings": sorted(set(warnings))}


def import_medical_pdf(path: str | Path, *, tenant_id: str,
                       store: PDFEvidenceStore | None = None,
                       chunk_size: int = 300, overlap: int = 40) -> dict:
    """Parse a text-layer PDF. Token limits are character estimates only.

Native load_pdf omits failed/empty pages and coordinates, so this adapter
retains them explicitly while reusing Document and the native chunker.
Neither extracted nor index text is classified as reviewed evidence.
"""
    import fitz

    if not tenant_id or not 0 <= overlap < chunk_size:
        raise ValueError("INVALID_PDF_CONFIGURATION")
    original = Path(path).read_bytes()
    file_hash = digest(original)
    record = {"schema_version": 1, "document_id": file_hash, "file_sha256": file_hash,
              "tenant_id": tenant_id, "parser_version": PARSER_VERSION,
              "parser_library_version": fitz.VersionBind,
              "status": "failed", "error": None, "pages": [], "chunks": [],
              "chunking": {"target_tokens_estimated": chunk_size, "overlap_tokens_estimated": overlap,
                           "estimator": "characters_divided_by_4", "cross_page": False},
              "evidence_level": "extracted_unreviewed", "index_text_policy": "exact_chunk_text",
              "reviewed_evidence": None}
    try:
        pdf = fitz.open(stream=original, filetype="pdf")
    except (RuntimeError, ValueError):
        record["error"] = "DAMAGED_OR_UNSUPPORTED_PDF"
    else:
        try:
            if pdf.is_encrypted:
                record["error"] = "ENCRYPTED_PDF"
            else:
                for number in range(len(pdf)):
                    try:
                        page = _extract_page(pdf[number])
                    except Exception:
                        page = {"text": "", "text_hash": digest(""), "status": "failed",
                                "blocks": [], "warnings": ["PAGE_EXTRACTION_FAILED"]}
                    page["page_number"] = number + 1
                    record["pages"].append(page)
                    document = Document(f"{file_hash}:{number + 1}", page["text"],
                                        {"page": number + 1}, "", "pdf")
                    for chunk in chunk_text(document.content, chunk_size, overlap, document.id, document.metadata):
                        if document.content[chunk.start_char:chunk.end_char] != chunk.content:
                            raise ValueError("NATIVE_CHUNK_OFFSET_MISMATCH")
                        text_hash = digest(chunk.content)
                        chunk_id = digest(f"{document.id}:{PARSER_VERSION}:{chunk.start_char}:{chunk.end_char}:{text_hash}")
                        record["chunks"].append({"chunk_id": chunk_id, "page_number": number + 1,
                                                 "start_char": chunk.start_char, "end_char": chunk.end_char,
                                                 "text": chunk.content, "text_hash": text_hash,
                                                 "token_estimate": chunk.token_estimate})
                statuses = {p["status"] for p in record["pages"]}
                record["status"] = "complete" if statuses and statuses <= {"parsed", "blank"} and record["chunks"] else "partial"
        finally:
            pdf.close()
    record = seal(record)
    if store is not None:
        store.save(record, original)
    return record
