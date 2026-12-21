"""Local, tenant-scoped PDF artifacts; separate from PubMed EvidenceBundle v1.

Hashes detect accidental corruption, not an attacker able to rewrite both data
and hashes. Filesystem permissions remain the security boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


def digest(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def canonical(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def seal(record: dict) -> dict:
    record = {k: v for k, v in record.items() if k != "record_hash"}
    return {**record, "record_hash": digest(canonical(record))}


def validate(record: dict) -> None:
    if record.get("schema_version") != 1 or seal(record)["record_hash"] != record.get("record_hash"):
        raise ValueError("PDF_RECORD_INTEGRITY")
    if record["document_id"] != record["file_sha256"]:
        raise ValueError("PDF_DOCUMENT_ID")
    pages = {p["page_number"]: p for p in record["pages"]}
    for page in pages.values():
        if digest(page["text"]) != page["text_hash"]:
            raise ValueError("PDF_PAGE_HASH")
    for chunk in record["chunks"]:
        page = pages[chunk["page_number"]]
        start, end = chunk["start_char"], chunk["end_char"]
        if not 0 <= start < end <= len(page["text"]):
            raise ValueError("PDF_CHUNK_OFFSET")
        if page["text"][start:end] != chunk["text"] or digest(chunk["text"]) != chunk["text_hash"]:
            raise ValueError("PDF_CHUNK_INTEGRITY")


class PDFEvidenceStore:
    """Immutable single-file commits including original PDF bytes (hex).

An exclusive reservation prevents concurrent overwrite. A stale reservation
after process death requires manual inspection; it is never auto-reclaimed.
Tenant IDs must come from trusted application context, never document metadata.
"""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, tenant_id: str, document_id: str) -> Path:
        if not tenant_id or not re.fullmatch(r"[0-9a-f]{64}", document_id):
            raise ValueError("INVALID_PDF_IDENTITY")
        return self.root / digest(tenant_id) / (document_id + ".json")

    def save(self, record: dict, original: bytes) -> Path:
        validate(record)
        if digest(original) != record["file_sha256"]:
            raise ValueError("PDF_SOURCE_HASH")
        path = self._path(record["tenant_id"], record["document_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_suffix(".lock")
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        temp = None
        try:
            os.close(fd)
            if path.exists():
                existing = self.load(record["tenant_id"], record["document_id"])
                if existing != record:
                    raise ValueError("PDF_IMMUTABLE_CONFLICT")
                return path
            payload = {"record": record, "original_pdf_hex": original.hex()}
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                json.dump(payload, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, path)
            return path
        finally:
            if temp is not None and temp.exists():
                temp.unlink()
            lock.unlink()

    def load(self, tenant_id: str, document_id: str) -> dict:
        payload = json.loads(self._path(tenant_id, document_id).read_text(encoding="utf-8"))
        record = payload["record"]
        if record["tenant_id"] != tenant_id or record["document_id"] != document_id:
            raise PermissionError("PDF_OWNERSHIP_MISMATCH")
        validate(record)
        if digest(bytes.fromhex(payload["original_pdf_hex"])) != record["file_sha256"]:
            raise ValueError("PDF_SOURCE_HASH")
        return record

    def read_chunk(self, tenant_id: str, document_id: str, chunk_id: str) -> str:
        record = self.load(tenant_id, document_id)
        for chunk in record["chunks"]:
            if chunk["chunk_id"] == chunk_id:
                page = record["pages"][chunk["page_number"] - 1]
                return page["text"][chunk["start_char"]:chunk["end_char"]]
        raise KeyError("PDF_CHUNK_NOT_FOUND")
