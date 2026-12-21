"""Local BM25/RRF checks plus opt-in real ONNX and Chroma integration."""
import json
import math
import os
import socket
from unittest.mock import AsyncMock

import pytest

from harness.ingestion.medical_pdf import import_medical_pdf
from harness.orchestrator.pdf_evidence import PDFEvidenceStore, seal
from harness.orchestrator.medical_bm25_index import MedicalBM25Index, bm25_scores, tokenize
from harness.orchestrator.medical_hybrid_retrieval import MedicalHybridRetrieval, RetrievalFailure, reciprocal_rank_fusion


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    original = socket.socket.connect
    def connect(sock, address):
        if isinstance(address, tuple) and address[0] not in {"127.0.0.1", "::1", "localhost"}:
            raise AssertionError("EXTERNAL_NETWORK_FORBIDDEN")
        return original(sock, address)
    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.fixture
def corpus(tmp_path):
    import fitz
    def create(name, texts, tenant="a"):
        path = tmp_path / (name + ".pdf")
        with fitz.open() as pdf:
            for text in texts:
                page = pdf.new_page()
                page.insert_text((40, 50), text)
            pdf.save(path)
        return import_medical_pdf(path, tenant_id=tenant, store=evidence)
    evidence = PDFEvidenceStore(tmp_path / "evidence")
    record = create("first", ["HbA1c and T2DM glucose monitoring.", "Exercise reduced blood pressure in hypertension."])
    sparse = MedicalBM25Index(evidence, tmp_path / "bm25")
    sparse.build("a", [record["document_id"]])
    return evidence, record, sparse, create


def test_bm25_formula():
    scores = bm25_scores([["copd", "copd"], ["asthma"]], ["copd"])
    expected = math.log(2) * (2 * 2.5) / (2 + 1.5 * (0.25 + 0.75 * 2 / 1.5))
    assert scores == pytest.approx([expected, 0])
    assert bm25_scores([], ["copd"]) == []
    assert bm25_scores([[]], ["copd"]) == [0]
    assert bm25_scores([["copd"]], ["copd", "copd"]) == bm25_scores([["copd"]], ["copd"])


def test_terms_and_empty(corpus):
    _, _, sparse, _ = corpus
    assert tokenize("HbA1c, T2DM; TNF-alpha (COPD).") == ["hba1c", "t2dm", "tnf", "alpha", "copd"]
    assert sparse.retrieve("a", "HBA1C!")[0]["reference"]["page_number"] == 1
    assert sparse.retrieve("a", "T2DM")[0]["reference"]["page_number"] == 1
    assert sparse.retrieve("a", "hba") == []
    assert sparse.retrieve("a", "unmatchedword") == []
    assert sparse.retrieve("a", "!!!") == []


def test_tenant_statistics_idempotency_and_reopen(corpus):
    evidence, record, sparse, create = corpus
    before = sparse.retrieve("a", "HbA1c")
    original_bytes = sparse._path("a").read_bytes()
    sparse.build("a", [record["document_id"], record["document_id"]])
    assert sparse._path("a").read_bytes() == original_bytes
    other = create("other", ["HbA1c " * 10], "b")
    sparse.build("b", [other["document_id"]])
    assert sparse.retrieve("a", "HbA1c") == before
    assert sparse.retrieve("b", "HbA1c")[0]["reference"]["tenant_id"] == "b"
    assert sparse.retrieve("unindexed", "HbA1c") == []
    assert MedicalBM25Index(evidence, sparse.root).retrieve("a", "HbA1c") == before


def test_replace_corpus_invalidates_old_document(corpus):
    _, record, sparse, create = corpus
    updated = create("updated", ["COPD airflow obstruction."])
    sparse.build("a", [updated["document_id"]])
    assert record["document_id"] not in sparse.corpus_snapshot("a")
    assert sparse.retrieve("a", "HbA1c") == []
    assert sparse.retrieve("a", "COPD")


@pytest.mark.parametrize("tamper", [True, False])
def test_source_tamper_or_valid_version_change(corpus, tamper):
    evidence, record, sparse, _ = corpus
    path = evidence._path("a", record["document_id"])
    payload = json.loads(path.read_text())
    if tamper:
        payload["record"]["pages"][0]["text"] = "tampered"
    else:
        payload["record"]["parser_version"] = "new-parser-version"
        payload["record"] = seal(payload["record"])
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        sparse.retrieve("a", "HbA1c")


def hit(key, score=1):
    return {"reference": {"chunk_id": key}, "score": score}


def test_rrf_formula_dedup_and_ties():
    rows = reciprocal_rank_fusion([hit("b"), hit("a"), hit("a")], [hit("a"), hit("b")])
    assert [r["hit"]["reference"]["chunk_id"] for r in rows] == ["a", "b"]
    assert rows[0]["rrf_score"] == pytest.approx(1 / 61 + 1 / 62)
    assert rows[0]["dense_rank"] == 2 and rows[0]["bm25_rank"] == 1
    assert reciprocal_rank_fusion([], []) == []
    assert reciprocal_rank_fusion([hit("a")], [], k=10)[0]["rrf_score"] == 1 / 11


@pytest.mark.parametrize("query,k", [("", 1), ("x", 0), ("x", 21)])
def test_invalid_input(corpus, query, k):
    with pytest.raises(ValueError):
        corpus[2].retrieve("a", query, k)


def fake_dense(sparse):
    class Dense:
        model, model_version = "fixture", "fixture-v1"
        def corpus_snapshot(self, tenant):
            return sparse.corpus_snapshot(tenant)
        async def retrieve(self, tenant, query, k):
            hits = sparse.retrieve(tenant, query, k)
            for item in hits:
                item["reference"].update(model=self.model, model_version=self.model_version)
            return hits
    return Dense()


@pytest.mark.asyncio
async def test_modes_and_failed_branches(corpus, monkeypatch):
    evidence, _, sparse, _ = corpus
    dense = fake_dense(sparse)
    hybrid = MedicalHybridRetrieval(evidence, dense, sparse)
    for mode in ["dense", "bm25", "hybrid"]:
        output = await hybrid.retrieve("a", "HbA1c", mode=mode)
        assert len(output["results"]) == 1
        assert output["complete_hybrid"] == (mode == "hybrid")
    assert (await hybrid.retrieve("a", "notfound"))["results"] == []
    monkeypatch.setattr(dense, "retrieve", AsyncMock(side_effect=RuntimeError("injected")))
    with pytest.raises(RetrievalFailure) as error:
        await hybrid.retrieve("a", "HbA1c")
    assert error.value.details["source"] == "dense"
    assert not error.value.details["complete_hybrid"]


@pytest.mark.asyncio
async def test_sparse_failure_and_model_mismatch(corpus, monkeypatch):
    evidence, _, sparse, _ = corpus
    dense = fake_dense(sparse)
    valid = await dense.retrieve("a", "HbA1c", 5)
    dense.retrieve = AsyncMock(return_value=valid)
    hybrid = MedicalHybridRetrieval(evidence, dense, sparse)
    with monkeypatch.context() as patch:
        patch.setattr(sparse, "retrieve", lambda *args: (_ for _ in ()).throw(ValueError("injected")))
        with pytest.raises(RetrievalFailure) as error:
            await hybrid.retrieve("a", "HbA1c")
        assert error.value.details["source"] == "bm25"
    valid[0]["reference"]["model_version"] = "wrong"
    with pytest.raises(RetrievalFailure) as error:
        await hybrid.retrieve("a", "HbA1c", mode="dense")
    assert error.value.details["source"] == "dense"


@pytest.mark.asyncio
async def test_real_offline_hybrid(corpus, tmp_path):
    model = os.environ.get("HARNESS_PDF_MODEL_PATH")
    if not model:
        pytest.skip("Explicit local model required; never downloaded by tests")
    from harness.orchestrator.medical_pdf_index import MedicalPDFIndex
    evidence, record, sparse, _ = corpus
    dense = MedicalPDFIndex(evidence, tmp_path / "dense", model)
    try:
        await dense.index_document("a", record["document_id"])
        hybrid = MedicalHybridRetrieval(evidence, dense, sparse)
        results = {}
        for mode in ["dense", "bm25", "hybrid"]:
            output = await hybrid.retrieve("a", "HbA1c T2DM glucose", top_k=2, mode=mode)
            results[mode] = output
            assert output["results"][0]["reference"]["page_number"] == 1
        assert results["hybrid"]["results"][0]["dense_rank"] == 1
        assert results["hybrid"]["results"][0]["bm25_rank"] == 1
        assert results["hybrid"]["results"][0]["rrf_score"] == pytest.approx(2 / 61)
        assert len({r["reference"]["chunk_id"] for r in results["hybrid"]["results"]}) == 2
        assert (await hybrid.retrieve("other-tenant", "HbA1c"))["results"] == []
        sparse.build("a", [])
        with pytest.raises(RetrievalFailure) as error:
            await hybrid.retrieve("a", "HbA1c")
        assert error.value.details["source"] == "corpus"
    finally:
        await dense.close()
