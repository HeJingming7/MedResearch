import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from harness.orchestrator.medical_approval import MedicalApprovalManager, ReleaseError, release_key
from harness.orchestrator.evidence import EvidenceStore
from harness.orchestrator.research_workflow import WorkflowRecord, workflow_key

OWNER = dict(sub="author", tenant_id="t", role="researcher")
APPROVER = dict(sub="reviewer", tenant_id="t", role="medical_approver")


@pytest_asyncio.fixture
async def setup_release(redis_client):
    r = redis_client
    from harness.safety.policies import PolicyStore, HarnessPolicy
    await PolicyStore(r).set(HarnessPolicy(tenant_id="t", hitl_required_for=["medical_report_release"],
        custom_metadata={"medical_release_enabled": True}))
    now = datetime.now(timezone.utc)
    doc = dict(pmid="1", doi=None, title="Mock title", abstract="Mock abstract", authors=[],
        journal=None, publication_date=None, publication_types=[], pubmed_url="https://pubmed.ncbi.nlm.nih.gov/1/",
        source="pubmed", retrieved_at=now.isoformat())
    ref = await EvidenceStore(r).save_bundle(tenant_id="t", workflow_id="w", query="question",
        retrieved_at=now.isoformat(), documents=[doc], pmids=["1"], missing_pmids=[])
    report = dict(research_question="question", search_source="pubmed", evidence_scope="metadata_and_abstracts",
        included_pmids=["1"], evidence_summary=[dict(text="Limited", pmids=["1"])], supported_findings=[],
        uncertain_findings=[], disputed_findings=[], limitations=["Abstract only"],
        references=[dict(pmid="1", title="Mock title", doi=None)], conclusion="Limited")
    wf = WorkflowRecord(workflow_id="w", tenant_id="t", submitted_by="author", mode="pubmed", include_analysis=True,
        analysis_run_id="a", request_hash="h", rq_job_id="j", queue="q", status="completed", created_at=now, updated_at=now,
        plan_id="w", plan={}, subtasks={n:dict(status="completed") for n in ("research","review","analysis")},
        evidence_reference=ref.model_dump(), evidence_progress={n:dict(complete=True, decision="approved") for n in ("research","review","analysis")},
        result=dict(report=report))
    await r.set(workflow_key("t","w"), wf.model_dump_json())
    return r, MedicalApprovalManager(r), wf


@pytest.mark.asyncio
async def test_approve_idempotent_and_independent(setup_release):
    r,m,w = setup_release
    before = await r.get(workflow_key("t","w"))
    pending = await m.request_release(OWNER,"w")
    rid = pending["approval"]["request_id"]
    assert pending["approval"]["status"] == "pending" and pending["permission"] is None
    with pytest.raises(ReleaseError, match="NOT_APPROVED"):
        await m.published_report(APPROVER,"w",rid)
    approved = await m.decide(APPROVER,"w",rid,"approved")
    assert await m.decide(APPROVER,"w",rid,"approved") == approved
    assert (await m.published_report(APPROVER,"w",rid))["report"] == w.result["report"]
    with pytest.raises(ReleaseError, match="CONFLICT"):
        await m.decide(APPROVER,"w",rid,"rejected")
    assert await r.get(workflow_key("t","w")) == before


@pytest.mark.asyncio
async def test_concurrent_decisions(setup_release):
    r,m,w = setup_release
    rid = (await m.request_release(OWNER,"w"))["approval"]["request_id"]
    results = await asyncio.gather(m.decide(APPROVER,"w",rid,"approved"), m.decide(APPROVER,"w",rid,"rejected"), return_exceptions=True)
    assert sum(isinstance(x,dict) for x in results) == 1
    assert sum(isinstance(x,ReleaseError) for x in results) == 1


@pytest.mark.asyncio
async def test_reject_and_expire(setup_release):
    r,m,w = setup_release
    rid = (await m.request_release(OWNER,"w"))["approval"]["request_id"]
    assert (await m.decide(APPROVER,"w",rid,"rejected"))["permission"] is None
    with pytest.raises(ReleaseError): await m.published_report(APPROVER,"w",rid)
    # Test expiration on a fresh release using a zero-second application TTL.
    await r.delete(release_key("t","w",rid))
    expired = MedicalApprovalManager(r, ttl_seconds=0)
    rec = await expired.request_release(OWNER,"w")
    assert rec["approval"]["status"] == "expired"
    with pytest.raises(ReleaseError,match="EXPIRED"):
        await expired.decide(APPROVER,"w",rid,"approved")


@pytest.mark.asyncio
@pytest.mark.parametrize("principal", [OWNER, dict(APPROVER,sub="author"), dict(APPROVER,tenant_id="other")])
async def test_permission_and_tenant(setup_release, principal):
    r,m,w=setup_release
    rid=(await m.request_release(OWNER,"w"))["approval"]["request_id"]
    with pytest.raises(ReleaseError): await m.decide(principal,"w",rid,"approved")


@pytest.mark.asyncio
@pytest.mark.parametrize("change",["report","evidence","missing","corrupt","owner"])
async def test_stale_or_bad_data(setup_release,change):
    r,m,w=setup_release
    rid=(await m.request_release(OWNER,"w"))["approval"]["request_id"]
    await m.decide(APPROVER,"w",rid,"approved")
    if change=="report":
        w.result["report"]["conclusion"]="Changed"
        await r.set(workflow_key("t","w"),w.model_dump_json())
    elif change=="owner":
        w.submitted_by=None
        await r.set(workflow_key("t","w"),w.model_dump_json())
    elif change=="evidence":
        key=EvidenceStore.key("t","w"); data=json.loads(await r.get(key)); data["documents"][0]["title"]="changed"
        await r.set(key,json.dumps(data))
    elif change=="missing": await r.delete(EvidenceStore.key("t","w"))
    else: await r.set(release_key("t","w",rid),"{")
    with pytest.raises(ReleaseError): await m.published_report(APPROVER,"w",rid)


@pytest.mark.asyncio
async def test_audit_and_storage_failure(setup_release,monkeypatch):
    r,m,w=setup_release
    rid=(await m.request_release(OWNER,"w"))["approval"]["request_id"]
    original=r.pipeline
    def broken():
        pipe=original(); pipe.execute=AsyncMock(side_effect=RuntimeError("private infrastructure details")); return pipe
    with monkeypatch.context() as patch:
        patch.setattr(r,"pipeline",broken)
        with pytest.raises(ReleaseError,match="STORAGE_OR_DATA|AUDIT_UNAVAILABLE"):
            await m.decide(APPROVER,"w",rid,"approved")
    assert (await m.status(APPROVER,"w",rid))["permission"] is None
    await m.decide(APPROVER,"w",rid,"approved")
    key=release_key("t","w",rid); rec=json.loads(await r.get(key)); rec["audit"]=[]
    await r.set(key,json.dumps(rec))
    with pytest.raises(ReleaseError): await m.published_report(APPROVER,"w",rid)


@pytest.mark.asyncio
async def test_signed_identity_no_dev_fallback(monkeypatch):
    from jose import jwt
    from harness.api import deps
    key="offline-test-signing-key-not-a-real-secret"
    monkeypatch.setattr(deps,"get_config",lambda:SimpleNamespace(jwt_secret_key=key,environment="dev"))
    assert await deps.get_optional_release_principal(None) is None
    claims=dict(APPROVER,exp=4102444800)
    token=jwt.encode(claims,key,algorithm="HS256")
    assert await deps.get_optional_release_principal(token)==APPROVER
    claims["role"]="service"
    assert await deps.get_optional_release_principal(jwt.encode(claims,key,algorithm="HS256")) is None
    monkeypatch.setattr(deps,"get_config",lambda:SimpleNamespace(jwt_secret_key=deps.DEFAULT_JWT_SECRET))
    assert await deps.get_optional_release_principal(token) is None


@pytest.mark.asyncio
async def test_http_boundary(setup_release):
    import httpx
    from fastapi import FastAPI
    from harness.api.deps import get_release_principal,get_redis
    from harness.api.routes.medical_approvals import router
    r,m,w=setup_release
    app=FastAPI();app.include_router(router)
    app.dependency_overrides[get_release_principal]=lambda:OWNER
    app.dependency_overrides[get_redis]=lambda:r
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://offline") as c:
        response=await c.post('/research-workflows/w/releases');assert response.status_code==201
        rid=response.json()['approval']['request_id'];url=f'/research-workflows/w/releases/{rid}'
        assert (await c.post(url+'/decision',json=dict(decision='approved'))).status_code==403
        app.dependency_overrides[get_release_principal]=lambda:APPROVER
        assert (await c.post(url+'/decision',json=dict(decision='approved',resolved_by='forged'))).status_code==422
        assert (await c.post(url+'/decision',json=dict(decision='approved'))).status_code==200
        assert (await c.get(url+'/report')).status_code==200
