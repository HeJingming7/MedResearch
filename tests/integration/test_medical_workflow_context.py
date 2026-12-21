"""HTTP submission + production async Job/Runner/agents, fake Redis and Mock LLM.

Does NOT claim actual RQ Worker consumption or live-model end-to-end testing.
"""
import copy
import json
import os
import socket
import uuid
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import fakeredis.aioredis
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from rq import Queue

from harness.core.config import Settings
from harness.core.context import LLMResponse, ToolResult
from harness.llm.router import LLMRouter
from harness.orchestrator.research_workflow import workflow_key
from harness.orchestrator.medical_workflow_context import FLAGS, PATHS, server_policy
from harness.workers import research_workflow_job as job


@pytest_asyncio.fixture
async def env(monkeypatch, tmp_path):
    for name in FLAGS + PATHS + ("context_budget", "retrieval_mode"):
        monkeypatch.delenv("HARNESS_MEDICAL_" + name.upper(), raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    def forbidden(*args, **kwargs):
        raise AssertionError("EXTERNAL_CALL_FORBIDDEN")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("harness.llm.openai_provider.OpenAIProvider._ensure_client", forbidden)
    cfg = Settings(_env_file=None, workspace_base_path=str(tmp_path / "runs"))
    monkeypatch.setattr("harness.core.config.get_config", lambda: cfg)
    monkeypatch.setattr(job, "Settings", lambda **kwargs: cfg)
    monkeypatch.setattr("harness.agents.base._LOG_DIR", tmp_path / "logs")
    fake = fakeredis.FakeServer()
    sync = fakeredis.FakeRedis(server=fake)
    def client(*args, **kwargs):
        return fakeredis.aioredis.FakeRedis(server=fake, decode_responses=True)
    redis = client()
    monkeypatch.setattr(job.aioredis, "from_url", client)
    from harness.observability.trace_recorder import TraceRecorder
    def trace(**kwargs):
        instance = TraceRecorder("redis://unused", log_dir=tmp_path / "traces")
        instance._client = client()
        return instance
    monkeypatch.setattr(TraceRecorder, "create", trace)
    from harness.api import deps
    from harness.api.routes import research_workflows as route
    queue = Queue("offline-enhancements", connection=sync)
    app = FastAPI()
    app.include_router(route.router, prefix="/research-workflows")
    app.dependency_overrides[deps.get_current_tenant] = lambda: "tenant-a"
    app.dependency_overrides[deps.get_redis] = lambda: redis
    app.dependency_overrides[route.get_submission_queue] = lambda: queue
    docs = [dict(pmid="1", title="Synthetic PubMed title", doi=None,
        abstract="Synthetic abstract describes blood pressure measurements. Limited evidence.", authors=[],
        journal="Synthetic", publication_date="2026", publication_types=[],
        pubmed_url="https://pubmed.ncbi.nlm.nih.gov/1/", source="pubmed", retrieved_at="2026-10-10T00:00:00+00:00")]
    state = SimpleNamespace(calls=[], reject=False, invalid_pmid=False, docs=docs, redis=redis, queue=queue)
    async def search(self, query, max_results=10):
        return ToolResult(data={"status": "ok", "records": copy.deepcopy(docs), "pmids": ["1"], "missing_pmids": []})
    monkeypatch.setattr("harness.tools.pubmed.PubMedSearchTool.search", search)
    async def complete(messages, **kwargs):
        data = json.loads(messages[0]["content"])
        system = kwargs["system"]
        name = "analysis" if "Analysis Agent" in system else "research" if "Research Agent" in system else "review"
        state.calls.append((name, data, system))
        if name == "research":
            result = {"analyses": [{"pmid": "999" if state.invalid_pmid else "1", "title": docs[0]["title"],
                "quote": "Synthetic abstract", "conclusion": "Limited evidence from the supplied abstract."}]}
        elif name == "review":
            claim = data["research_analyses"][0]
            result = {"assessment": "Mock source audit", "reviewed_pmids": ["1"], "non_blocking_notes": [],
                "needs_clarification": [], "blocking_issues": [{"pmid": "1", "claim_id": claim["claim_id"],
                "claim": claim["conclusion"], "reason": "Unsupported claim", "evidence": None}] if state.reject else []}
        else:
            finding = {"text": "Limited abstract evidence", "pmids": ["1"]}
            result = {"research_question": "blood pressure", "search_source": "pubmed", "evidence_scope": "metadata_and_abstracts",
                "included_pmids": ["1"], "evidence_summary": [finding], "supported_findings": [finding],
                "uncertain_findings": [], "disputed_findings": [], "limitations": ["Synthetic abstract only"],
                "references": [{"pmid": "1", "title": docs[0]["title"], "doi": None}], "conclusion": "Limited evidence."}
        return LLMResponse(content=json.dumps(result), input_tokens=10, output_tokens=20, provider="offline", model="mock")
    def router(cfg):
        async def healthy():
            return True
        instance = LLMRouter()
        instance.register(SimpleNamespace(provider_name="offline", model="mock", complete=complete, health_check=healthy))
        return instance
    monkeypatch.setattr("harness.llm.factory.build_router", router)
    async def submit():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            response = await http.post("/research-workflows", json={"question": "blood pressure", "mode": "pubmed", "include_analysis": True},
                                      headers={"Idempotency-Key": "test"})
            assert response.status_code == 202, response.text
            state.record = response.json()
        return state.record
    async def execute():
        try:
            await job._execute_workflow(state.record["workflow_id"], "tenant-a", state.record["rq_job_id"])
        except RuntimeError:
            pass
        return json.loads(await redis.get(workflow_key("tenant-a", state.record["workflow_id"])))
    state.submit, state.execute = submit, execute
    yield state
    await redis.aclose()
    sync.close()


def enable(monkeypatch, **flags):
    for key, value in flags.items():
        monkeypatch.setenv("HARNESS_MEDICAL_" + key.upper(), str(value).lower())


@pytest.mark.asyncio
async def test_default_no_enhancement_and_full_job(env, monkeypatch):
    def forbidden(*args):
        raise AssertionError("DISABLED_ENHANCEMENT_CALLED")
    monkeypatch.setattr("harness.orchestrator.medical_workflow_context.WorkflowMedicalContext.__init__", forbidden)
    await env.submit()
    wf = await env.execute()
    assert wf["status"] == "completed", json.dumps(wf["evidence_progress"])
    assert [c[0] for c in env.calls] == ["research", "review", "analysis"]
    assert "medical_context" not in env.calls[0][1]
    assert wf["medical_enhancements"] == {}


@pytest.mark.asyncio
async def test_context_actual_request_and_pubmed_boundary(env, monkeypatch):
    enable(monkeypatch, enable_medical_context=True)
    await env.submit()
    wf = await env.execute()
    assert wf["status"] == "completed", json.dumps(wf["evidence_progress"])
    request = env.calls[0][1]
    assert request["medical_context"]["required_data"]["pubmed_evidence"] == request["evidence"]
    assert wf["evidence_progress"]["enhancements"]["requests"][0]["dispatch"] == "response_received"
    assert all("medical_context" not in json.dumps(c[1]) for c in env.calls[1:])
    assert wf["result"]["report"]["included_pmids"] == ["1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["budget", "policy", "pdf_missing", "model_missing", "review_rejected", "invalid_pmid"])
async def test_fail_closed(env, monkeypatch, tmp_path, failure):
    enable(monkeypatch, enable_medical_context=True)
    if failure == "budget":
        monkeypatch.setenv("HARNESS_MEDICAL_CONTEXT_BUDGET", "128")
    if failure in {"pdf_missing", "model_missing"}:
        enable(monkeypatch, enable_pdf_retrieval=True)
        for path in PATHS:
            monkeypatch.setenv("HARNESS_MEDICAL_" + path.upper(), str(tmp_path / path))
    await env.submit()
    if failure == "policy":
        monkeypatch.setenv("HARNESS_MEDICAL_CONTEXT_BUDGET", "5000")
    env.reject = failure == "review_rejected"
    env.invalid_pmid = failure == "invalid_pmid"
    wf = await env.execute()
    assert wf["status"] != "completed", wf
    assert wf["subtasks"]["analysis"]["status"] == "skipped"
    if failure not in {"review_rejected", "invalid_pmid"}:
        assert env.calls == []
        assert wf["evidence_progress"]["enhancements"]["status"] == "failed"
    if failure == "budget":
        assert wf["evidence_progress"]["enhancements"]["error"] == "MEDICAL_CONTEXT_NEEDS_BATCH"
        omitted = wf["evidence_progress"]["enhancements"]["requests"][0]["omitted"]
        assert any(source["kind"] == "pubmed" for item in omitted for source in item.get("sources", []))


@pytest_asyncio.fixture
async def augmented(env, monkeypatch, tmp_path):
    model = os.environ.get("HARNESS_PDF_MODEL_PATH")
    if not model:
        pytest.skip("Local BGE assets required; no downloads")
    import fitz
    from harness.ingestion.medical_pdf import import_medical_pdf
    from harness.orchestrator.pdf_evidence import PDFEvidenceStore
    from harness.orchestrator.medical_pdf_index import MedicalPDFIndex
    from harness.orchestrator.medical_bm25_index import MedicalBM25Index, reference
    from harness.orchestrator.medical_memory import MedicalResearchMemory, MedicalSources
    root = tmp_path.parent / uuid.uuid4().hex[:8]
    root.mkdir()
    path = root / "synthetic.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 50), "PDF_AUX_MARKER blood pressure research. Synthetic unreviewed candidate.")
        pdf.save(path)
    store = PDFEvidenceStore(root / "pdf")
    record = import_medical_pdf(path, tenant_id="tenant-a", store=store)
    dense = MedicalPDFIndex(store, root / "dense", model)
    await dense.index_document("tenant-a", record["document_id"])
    await dense.close()
    sparse = MedicalBM25Index(store, root / "sparse")
    sparse.build("tenant-a", [record["document_id"]])
    memory = MedicalResearchMemory(root / "memory", model, MedicalSources(store))
    source = {"kind": "pdf", "reference": reference(record, record["chunks"][0])}
    historic = await memory.remember_review("tenant-a", "historic-workflow", "series", {
        "decision": "approved", "assessment": "HISTORY_AUX_MARKER blood pressure research; not a verified medical fact."}, [source])
    await memory.close()
    paths = dict(pdf_evidence_root=root / "pdf", pdf_index_root=root / "dense", bm25_root=root / "sparse",
                 memory_root=root / "memory", model_directory=model)
    for key, value in paths.items():
        monkeypatch.setenv("HARNESS_MEDICAL_" + key.upper(), str(value))
    env.memory, env.historic, env.pdf_record, env.pdf_store = memory, historic, record, store
    env.dense = dense
    yield env
    await memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["pdf", "memory", "all"])
async def test_auxiliary_in_real_production_request(augmented, monkeypatch, mode):
    s = augmented
    enable(monkeypatch, enable_pdf_retrieval=mode in {"pdf", "all"},
           enable_research_memory=mode in {"memory", "all"}, enable_medical_context=mode == "all")
    await s.submit()
    wf = await s.execute()
    assert wf["status"] == "completed", json.dumps(wf["evidence_progress"])
    research = json.dumps(s.calls[0][1])
    assert ("PDF_AUX_MARKER" in research) == (mode in {"pdf", "all"})
    assert ("HISTORY_AUX_MARKER" in research) == (mode in {"memory", "all"})
    assert "medical_context" in research
    for name, data, _ in s.calls[1:]:
        assert name in {"review", "analysis"}
        assert "PDF_AUX_MARKER" not in json.dumps(data)
        assert "HISTORY_AUX_MARKER" not in json.dumps(data)
        assert "medical_context" not in json.dumps(data)
    assert wf["result"]["report"]["search_source"] == "pubmed"
    if mode in {"memory", "all"}:
        from harness.orchestrator.evidence import EvidenceStore
        s.memory.sources.pubmed = EvidenceStore(s.redis)
        saved = wf["evidence_progress"]["enhancements"]["memory_write"]["memory_id"]
        record = await s.memory.get("tenant-a", saved)
        assert [item["kind"] for item in record["body"]["sources"]] == ["pubmed"]
        assert record["body"]["evidence_status"] == "historical_lead_unverified"
    if mode == "all" and os.environ.get("HARNESS_MEDICAL_TEST_REPORT"):
        path = Path(os.environ["HARNESS_MEDICAL_TEST_REPORT"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"test_level": "ASGI_HTTP_production_async_Job_native_agents_Mock_LLM_fake_Redis",
            "actual_RQ_worker_consumed": False, "live_model_called": False,
            "workflow_id": wf["workflow_id"], "status": wf["status"],
            "run_ids": {name: wf[name + "_run_id"] for name in ("research", "review", "analysis")},
            "model_request_order": [call[0] for call in s.calls],
            "pdf_in_research_input": True, "history_in_research_input": True,
            "auxiliary_sources_not_forwarded_to_review_analysis": True,
            "audit": wf["evidence_progress"]["enhancements"]}, indent=2), encoding="utf-8")


@pytest.mark.asyncio
async def test_retired_memory_not_in_request(augmented, monkeypatch):
    s = augmented
    s.memory.retire("tenant-a", s.historic["memory_id"])
    enable(monkeypatch, enable_research_memory=True)
    await s.submit()
    wf = await s.execute()
    assert wf["status"] == "completed", wf["evidence_progress"]
    assert "HISTORY_AUX_MARKER" not in json.dumps(s.calls[0][1])
    assert wf["evidence_progress"]["enhancements"]["memory"]["excluded"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["index_missing", "model_version", "source_hash"])
async def test_real_index_errors_no_model_request(augmented, monkeypatch, failure):
    s = augmented
    enable(monkeypatch, enable_pdf_retrieval=True)
    if failure == "index_missing":
        with s.dense._lock("tenant-a"):
            s.dense._write_states("tenant-a", {})
    elif failure == "model_version":
        with s.dense._lock("tenant-a"):
            states = s.dense._states("tenant-a")
            states[s.pdf_record["document_id"]]["model_version"] = "wrong"
            s.dense._write_states("tenant-a", states)
    else:
        path = s.pdf_store._path("tenant-a", s.pdf_record["document_id"])
        payload = json.loads(path.read_text())
        payload["record"]["pages"][0]["text"] = "tampered"
        path.write_text(json.dumps(payload))
    await s.submit()
    wf = await s.execute()
    assert wf["status"] == "failed" and not s.calls
    assert wf["evidence_progress"]["enhancements"]["error"] == "MEDICAL_PDF_RETRIEVAL_FAILED"


@pytest.mark.asyncio
async def test_reproducible_assembly_and_scope(augmented, monkeypatch):
    from harness.orchestrator.research_workflow import WorkflowRecord
    from harness.orchestrator.medical_workflow_context import WorkflowMedicalContext
    from harness.orchestrator.evidence import EvidenceStore, EvidenceError
    s = augmented
    enable(monkeypatch, enable_pdf_retrieval=True, enable_research_memory=True, enable_medical_context=True)
    record = WorkflowRecord.model_validate(await s.submit())
    store = EvidenceStore(s.redis)
    ref = await store.save_bundle(tenant_id="tenant-a", workflow_id=record.workflow_id, query="blood pressure",
        retrieved_at=s.docs[0]["retrieved_at"], documents=s.docs, pmids=["1"], missing_pmids=[])
    audits = []
    async def persist(name, progress):
        audits.append(copy.deepcopy(progress))
    medical = WorkflowMedicalContext(record, s.redis, store, persist)
    await medical.initialize()
    ctx = SimpleNamespace(tenant_id="tenant-a", metadata={"workflow_id": record.workflow_id, "query": "blood pressure"})
    try:
        first = await medical.augment(ctx, {"documents": s.docs}, ref.model_dump())
        second = await medical.augment(ctx, {"documents": s.docs}, ref.model_dump())
        assert first == second
        assert audits[-1]["requests"][0]["input_hash"] == audits[-1]["requests"][1]["input_hash"]
        ctx.tenant_id = "tenant-b"
        with pytest.raises(EvidenceError, match="SCOPE_MISMATCH"):
            await medical.augment(ctx, {"documents": s.docs}, ref.model_dump())
    finally:
        await medical.close()
