"""Generated real PDF fixtures; only partial-page failure uses fault injection."""
import json

import fitz
import pytest

from harness.ingestion import medical_pdf
from harness.ingestion.medical_pdf import import_medical_pdf
from harness.orchestrator.pdf_evidence import PDFEvidenceStore


def make_pdf(path, texts=("First medical paragraph. Evidence remains unreviewed.",), encrypted=False):
    with fitz.open() as pdf:
        for text in texts:
            page = pdf.new_page()
            if text:
                page.insert_textbox((40, 40, 550, 800), text)
        options = {"encryption": fitz.PDF_ENCRYPT_AES_256, "owner_pw": "fixture-owner", "user_pw": "fixture-user"} if encrypted else {}
        pdf.save(path, **options)
    return path


def test_text_multipage_offsets_hashes_repeat_and_tenants(tmp_path):
    source = make_pdf(tmp_path / "paper.pdf", ("Paragraph one. " * 90, "Second page evidence."))
    store = PDFEvidenceStore(tmp_path / "store")
    record = import_medical_pdf(source, tenant_id="tenant-a", store=store)
    assert record["status"] == "complete"
    assert [p["page_number"] for p in record["pages"]] == [1, 2]
    assert record["pages"][0]["blocks"][0]["bbox"]
    assert import_medical_pdf(source, tenant_id="tenant-a", store=store) == record
    assert store.load("tenant-a", record["document_id"]) == record
    for chunk in record["chunks"]:
        assert store.read_chunk("tenant-a", record["document_id"], chunk["chunk_id"]) == chunk["text"]
    with pytest.raises(FileNotFoundError):
        store.load("tenant-b", record["document_id"])
    with pytest.raises(ValueError, match="IMMUTABLE_CONFLICT"):
        import_medical_pdf(source, tenant_id="tenant-a", store=store, chunk_size=100)
    changed = make_pdf(tmp_path / "changed.pdf", ("Changed evidence",))
    assert import_medical_pdf(changed, tenant_id="tenant-a")["document_id"] != record["document_id"]


@pytest.mark.parametrize("target", ["text", "original"])
def test_tampering(tmp_path, target):
    source = make_pdf(tmp_path / "paper.pdf")
    store = PDFEvidenceStore(tmp_path / "store")
    record = import_medical_pdf(source, tenant_id="a", store=store)
    path = store._path("a", record["document_id"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    if target == "text":
        payload["record"]["pages"][0]["text"] = "tampered"
    else:
        payload["original_pdf_hex"] = b"changed".hex()
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        store.load("a", record["document_id"])


@pytest.mark.parametrize("kind, expected", [("blank", "blank"), ("scan", "suspected_scan"), ("columns", "uncertain")])
def test_layout_statuses(tmp_path, kind, expected):
    path = tmp_path / "layout.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        if kind == "scan":
            pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 30, 30), False)
            pix.clear_with(128)
            page.insert_image(fitz.Rect(40, 40, 200, 200), pixmap=pix)
        if kind == "columns":
            page.insert_text((40, 50), "Left column\nLeft evidence")
            page.insert_text((320, 50), "Right column\nRight evidence")
        pdf.save(path)
    record = import_medical_pdf(path, tenant_id="a")
    assert record["pages"][0]["status"] == expected
    assert record["status"] == "partial"


def test_damaged_and_encrypted(tmp_path):
    damaged = tmp_path / "broken.pdf"
    damaged.write_bytes(b"not a PDF")
    assert import_medical_pdf(damaged, tenant_id="a")["error"] == "DAMAGED_OR_UNSUPPORTED_PDF"
    encrypted = make_pdf(tmp_path / "encrypted.pdf", encrypted=True)
    assert import_medical_pdf(encrypted, tenant_id="a")["error"] == "ENCRYPTED_PDF"


def test_partial_page_fault_injection(tmp_path, monkeypatch):
    source = make_pdf(tmp_path / "paper.pdf", ("First page", "Second page"))
    original = medical_pdf._extract_page
    def extract(page):
        if page.number == 1:
            raise RuntimeError("injected failure")
        return original(page)
    monkeypatch.setattr(medical_pdf, "_extract_page", extract)
    record = import_medical_pdf(source, tenant_id="a")
    assert record["status"] == "partial"
    assert [p["status"] for p in record["pages"]] == ["parsed", "failed"]
    assert record["chunks"]
