"""Opt-in real local ONNX/Chroma tests. No downloads or external services."""
import json
import os
from pathlib import Path
import shutil
import socket

import numpy as np
import pytest

from harness.memory.embedder import FastEmbedEmbedder
from harness.memory.local_embedding_model import file_hash, manifest_hash
from harness.orchestrator.medical_pdf_index import MedicalPDFIndex
from harness.orchestrator.pdf_evidence import PDFEvidenceStore
from harness.ingestion.medical_pdf import import_medical_pdf


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    original = socket.socket.connect
    def deny_external(sock, address):
        if isinstance(address, tuple) and address[0] not in {"127.0.0.1", "::1", "localhost"}:
            raise AssertionError("NETWORK_FORBIDDEN")
        return original(sock, address)
    monkeypatch.setattr(socket.socket, "connect", deny_external)


@pytest.fixture
def model():
    path = os.environ.get("HARNESS_PDF_MODEL_PATH")
    if not path:
        pytest.skip("Set HARNESS_PDF_MODEL_PATH to verified local model; tests never download")
    return Path(path)


@pytest.fixture
def setup(tmp_path, model):
    import fitz
    source = tmp_path / "synthetic.pdf"
    with fitz.open() as pdf:
        for text in ["Hypertension trial: exercise reduced systolic blood pressure.\nSynthetic educational fixture; not clinical evidence.",
                     "Diabetes study: glucose monitoring records blood sugar.\nSynthetic educational fixture; not clinical evidence."]:
            page = pdf.new_page()
            page.insert_text((40, 50), text)
        pdf.save(source)
    evidence = PDFEvidenceStore(tmp_path / "evidence")
    record = import_medical_pdf(source, tenant_id="test-a", store=evidence)
    index = MedicalPDFIndex(evidence, tmp_path / "index", model)
    return index, record


@pytest.mark.asyncio
async def test_real_vectors_idempotency_tenants_reopen(setup, model):
    index, record = setup
    vectors = await index.embedder.embed(["blood pressure", "blood pressure"])
    assert len(vectors[0]) == index.embedder.dimensions == 384
    np.testing.assert_allclose(vectors[0], vectors[1], atol=1e-7)
    state = await index.index_document("test-a", record["document_id"])
    assert state["status"] == "ready"
    assert await index.index_document("test-a", record["document_id"]) == state
    assert await index._store("test-a").count() == len(record["chunks"])
    hits = await index.retrieve("test-a", "exercise blood pressure hypertension", 1)
    assert "Hypertension" in hits[0]["text"]
    assert hits[0]["reference"]["page_number"] == 1
    assert hits[0]["status"] == "retrieved_unreviewed"
    assert len(await index.retrieve("test-a", "medical study", 2)) == 2
    assert (await index._store("test-a")._ensure_collection())._embedding_function is None
    assert await index.retrieve("test-b", "blood pressure") == []
    await index.close()
    reopened = MedicalPDFIndex(index.evidence, index.root, model)
    assert (await reopened.retrieve("test-a", "exercise blood pressure hypertension", 1))[0]["text"] == hits[0]["text"]
    await reopened.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("query,k", [("", 1), ("   ", 1), ("query", 0), ("query", 21), ("query", True)])
async def test_invalid_queries(setup, query, k):
    with pytest.raises(ValueError):
        await setup[0].retrieve("test-a", query, k)


@pytest.mark.asyncio
async def test_missing_model_offline(tmp_path):
    embedder = FastEmbedEmbedder(local_model_path=str(tmp_path / "missing"), offline=True)
    with pytest.raises(FileNotFoundError):
        await embedder.embed(["test"])
    with pytest.raises(ValueError, match="OFFLINE_MODEL_PATH_REQUIRED"):
        await FastEmbedEmbedder(offline=True).embed(["test"])


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["source", "chunk", "metadata", "missing"])
async def test_corruption_rejected(setup, fault):
    index, record = setup
    await index.index_document("test-a", record["document_id"])
    path = index.evidence._path("test-a", record["document_id"])
    if fault == "metadata":
        collection = await index._store("test-a")._ensure_collection()
        collection.update(ids=[record["chunks"][0]["chunk_id"]], metadatas=[{"page_number": 999}])
    elif fault == "missing":
        path.unlink()
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if fault == "source":
            payload["original_pdf_hex"] = b"modified".hex()
        else:
            payload["record"]["chunks"][0]["text_hash"] = "modified"
        path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError)):
        await index.retrieve("test-a", "blood pressure")
    await index.close()


@pytest.mark.asyncio
async def test_failure_state_and_building(setup, monkeypatch):
    index, record = setup
    store = index._store("test-a")
    upsert = store.upsert
    count = 0
    async def fail_second(*args, **kwargs):
        nonlocal count
        count += 1
        assert index._states("test-a")[record["document_id"]]["status"] == "building"
        if count == 2:
            raise RuntimeError("injected write failure")
        await upsert(*args, **kwargs)
    monkeypatch.setattr(store, "upsert", fail_second)
    with pytest.raises(RuntimeError):
        await index.index_document("test-a", record["document_id"])
    assert index._states("test-a")[record["document_id"]]["status"] == "failed"
    with pytest.raises(ValueError, match="NOT_READY"):
        await index.retrieve("test-a", "pressure")
    with pytest.raises(ValueError, match="OPERATOR_REVIEW"):
        await index.index_document("test-a", record["document_id"])
    await index.close()


@pytest.mark.asyncio
async def test_model_version_isolation(setup, model, tmp_path):
    index, record = setup
    await index.index_document("test-a", record["document_id"])
    alternate = tmp_path / "model-version"
    alternate.mkdir()
    manifest = json.loads((model / "manifest.json").read_text())
    for name in manifest["files"]:
        shutil.copyfile(model / name, alternate / name)
    config = alternate / "config.json"
    config.write_text(config.read_text() + "\n")
    manifest["files"]["config.json"] = {"sha256": file_hash(config), "bytes": config.stat().st_size}
    manifest["content_hash"] = manifest_hash(manifest["files"])
    (alternate / "manifest.json").write_text(json.dumps(manifest))
    other = MedicalPDFIndex(index.evidence, index.root, alternate)
    assert other.model_version != index.model_version
    assert await other.retrieve("test-a", "pressure") == []
    assert (await other.index_document("test-a", record["document_id"]))["status"] == "ready"
    assert await other._store("test-a").count() == 2
    assert await index._store("test-a").count() == 2
    await index.close()
    await other.close()


def test_actual_token_budget(setup):
    with pytest.raises(ValueError, match="TOKEN_LIMIT"):
        setup[0]._check_tokens(["hypertension " * 600])


@pytest.mark.asyncio
async def test_native_fastembed_default_compatible(monkeypatch):
    import fastembed
    calls = []
    class LocalFake:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))
        def embed(self, texts):
            return [np.ones(384) for _ in texts]
    monkeypatch.setattr(fastembed, "TextEmbedding", LocalFake)
    assert len((await FastEmbedEmbedder().embed(["test"]))[0]) == 384
    assert calls == [(("BAAI/bge-small-en-v1.5",), {})]
