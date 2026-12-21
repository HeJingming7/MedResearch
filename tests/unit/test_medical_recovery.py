"""B10.2: FakeRedis, native Job/Scheduler/agents, no network or RQ claim."""
import asyncio
import copy
import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from tests.unit.test_research_workflow import offline
from tests.unit.test_research_tool_calling import DOC
from harness.core.context import LLMResponse, ToolCall, ToolResult
from harness.orchestrator.medical_recovery import (
    MedicalRecovery, RecoveryError, acquire, checkpoint_key, decode, initial_checkpoint, seal)
from harness.orchestrator.research_workflow import WorkflowRecord, workflow_key, save_owned_workflow
from harness.orchestrator.runner import AgentRunner
from harness.workers import research_workflow_job as job


@pytest_asyncio.fixture
async def setup(offline, monkeypatch, redis_client, tmp_path):
    from harness.agents.research_workflow import build_research_review_plan
    from harness.llm.router import LLMRouter
    from harness.observability.trace_recorder import TraceRecorder
    monkeypatch.setenv("HARNESS_MEDICAL_RECOVERY", "1")
    monkeypatch.setenv("HARNESS_RESEARCH_TOOL_CALLING", "0")
    monkeypatch.setenv("HARNESS_RESEARCH_MCP", "0")
    monkeypatch.setattr("socket.socket.connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network forbidden")))
    monkeypatch.setattr(job, "Settings", lambda **kw: offline)
    monkeypatch.setattr(job, "_close_agent", AsyncMock())
    # Keep fixture client alive across simulated process boundaries.
    monkeypatch.setattr(redis_client, "aclose", AsyncMock())
    monkeypatch.setattr(job.aioredis, "from_url", lambda *a, **k: redis_client)
    monkeypatch.setattr("harness.llm.router._BACKOFF_DELAYS", (0,))
    def trace(**kw):
        recorder = TraceRecorder("unused", tmp_path / "traces")
        recorder._client = redis_client
        return recorder
    monkeypatch.setattr("harness.observability.trace_recorder.TraceRecorder.create", trace)
    state = SimpleNamespace(calls=[], searches=[], fail=None)
    async def search(self, ctx, args):
        state.searches.append(copy.deepcopy(args))
        return ToolResult(data=dict(status="ok", records=[DOC], pmids=["1"], missing_pmids=[]))
    monkeypatch.setattr("harness.tools.pubmed.PubMedSearchTool.execute", search)
    async def complete(messages, **kw):
        name = "select" if kw.get("tools") else ("research" if "You are the Research Agent." in kw["system"] else
            "review" if "You are the Review Agent." in kw["system"] else "analysis")
        state.calls.append(name)
        if state.fail == name:
            raise TimeoutError("no response")
        if name == "select":
            return LLMResponse(content="", tool_calls=[ToolCall("one", "pubmed_evidence", {"query": "mock", "max_results": 1})])
        if name == "research":
            result = dict(analyses=[dict(pmid="1", title=DOC["title"], quote=DOC["abstract"], conclusion="Limited evidence.")])
        elif name == "review":
            result = dict(assessment="Checked", blocking_issues=[], non_blocking_notes=[], needs_clarification=[], reviewed_pmids=["1"])
        else:
            result = dict(research_question="mock", search_source="pubmed", evidence_scope="metadata_and_abstracts",
                included_pmids=["1"], evidence_summary=[dict(text="Limited evidence.", pmids=["1"])],
                supported_findings=[], uncertain_findings=[], disputed_findings=[], limitations=["Abstract only."],
                references=[dict(pmid="1", title=DOC["title"], doi=None)], conclusion="Limited evidence.")
        return LLMResponse(content=json.dumps(result), input_tokens=10, output_tokens=10, provider="mock", model="mock")
    def router(cfg):
        r = LLMRouter()
        r.register(SimpleNamespace(provider_name="mock", model="mock", complete=complete, health_check=AsyncMock(return_value=True)))
        return r
    monkeypatch.setattr("harness.llm.factory.build_router", router)
    plan = build_research_review_plan(mode="pubmed", include_analysis=True)
    for st in plan.subtasks:
        st.metadata.update(query="mock", max_results=1)
    now = datetime.now(UTC)
    wf = WorkflowRecord(workflow_id=plan.plan_id, tenant_id="recovery-test", mode="pubmed", include_analysis=True,
        recovery_version=1, request_hash="test", rq_job_id="original", queue="isolated", created_at=now, updated_at=now,
        plan_id=plan.plan_id, plan=asdict(plan), subtasks={n: dict(status="pending", run_id=None) for n in ("research", "review", "analysis")})
    state.wf, state.redis = wf, redis_client
    state.wk, state.ck = workflow_key(wf.tenant_id, wf.workflow_id), checkpoint_key(wf.tenant_id, wf.workflow_id)
    await redis_client.set(state.wk, wf.model_dump_json())
    await redis_client.set(state.ck, seal(initial_checkpoint(wf)))
    async def read():
        return WorkflowRecord.model_validate_json(await redis_client.get(state.wk))
    async def run(resume=False):
        return await job._execute_workflow(wf.workflow_id, wf.tenant_id, wf.rq_job_id, resume=resume)
    state.read, state.run = read, run
    return state


class Crash(BaseException):
    """Simulate a hard process exit, bypassing normal Exception handling."""


@pytest.mark.asyncio
@pytest.mark.parametrize("after", ["research", "review", "analysis"])
async def test_resume_completed_prefix(setup, monkeypatch, after):
    s = setup
    original = MedicalRecovery.save_node
    snapshot = {}
    async def crash(self, record):
        await original(self, record)
        if record.agent_type == after:
            snapshot.update(wf=await s.redis.get(s.wk), cp=await s.redis.get(s.ck))
            raise RuntimeError("injected boundary failure")
    monkeypatch.setattr(MedicalRecovery, "save_node", crash)
    # Restore captured FakeRedis bytes at the crash boundary, excluding normal
    # exception cleanup. This is a boundary simulation, not an OS crash test.
    with pytest.raises(RuntimeError):
        await s.run()
    await s.redis.set(s.wk, snapshot["wf"])
    await s.redis.set(s.ck, snapshot["cp"])
    previous = await s.read()
    # Persisted marker emulates the independent B9 record; recovery must not touch it.
    await s.redis.set("harness:medical_release:test", "approval-audit-unchanged")
    monkeypatch.setattr(MedicalRecovery, "save_node", original)
    monkeypatch.setattr("harness.orchestrator.medical_recovery.executor_stopped", lambda executor: True)
    await s.run(resume=True)
    final = await s.read()
    assert final.status == "completed"
    assert s.calls == ["research", "review", "analysis"] and len(s.searches) == 1
    assert final.research_run_id == previous.research_run_id
    if after != "research":
        assert final.review_run_id == previous.review_run_id
    assert await s.redis.get("harness:medical_release:test") == "approval-audit-unchanged"
    assert len({final.research_run_id, final.review_run_id, final.analysis_run_id}) == 3
    cp = decode(await s.redis.get(s.ck), final.tenant_id, final.workflow_id)
    assert cp["recovery_epoch"] == 2 and cp["recovery_status"] == "COMPLETED"
    assert await s.redis.ttl(s.ck) == -1


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_mode", [False, True])
async def test_full_job_ledger_and_duplicate(setup, monkeypatch, tool_mode):
    s = setup
    if tool_mode:
        monkeypatch.setenv("HARNESS_RESEARCH_TOOL_CALLING", "1")
        await s.redis.set(s.ck, seal(initial_checkpoint(s.wf)))
    await s.run()
    wf = await s.read()
    cp = decode(await s.redis.get(s.ck), wf.tenant_id, wf.workflow_id)
    assert wf.status == "completed"
    assert len(cp["operations"]) == (5 if tool_mode else 4)
    assert all(op["state"] == "completed" and op["result_hash"] for op in cp["operations"].values())
    count = len(s.calls)
    assert (await s.run())["executed"] is False
    assert len(s.calls) == count
    assert set(await MedicalRecovery(s.redis, wf).reusable(AgentRunner(s.redis, None))) == {"research", "review", "analysis"}


@pytest.mark.asyncio
async def test_default_off_and_history_refused(setup, monkeypatch):
    s = setup
    monkeypatch.setenv("HARNESS_MEDICAL_RECOVERY", "0")
    s.wf.recovery_version = None
    await s.redis.set(s.wk, s.wf.model_dump_json())
    await s.redis.delete(s.ck)
    await s.run()
    assert (await s.read()).status == "completed" and not await s.redis.exists(s.ck)
    with pytest.raises(RecoveryError, match="BLOCKED"):
        await s.run(resume=True)


@pytest.mark.asyncio
async def test_provider_timeout_cannot_resend(setup, monkeypatch):
    s = setup
    s.fail = "research"
    with pytest.raises(RuntimeError):
        await s.run()
    assert s.calls == ["research"]
    assert (await s.read()).status == "interrupted"
    monkeypatch.setattr("harness.orchestrator.medical_recovery.executor_stopped", lambda executor: True)
    with pytest.raises(RecoveryError, match="UNCERTAIN"):
        await s.run(resume=True)
    assert s.calls == ["research"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["model", "pubmed", "mcp"])
async def test_reserved_and_repeated_operations(setup, monkeypatch, kind):
    s = setup
    wf = await acquire(s.redis, s.wf, "owner")
    recovery = MedicalRecovery(s.redis, wf)
    async def crash():
        raise Crash()
    with pytest.raises(Crash):
        await recovery.call("research", kind, 1, {}, crash)
    never = AsyncMock()
    with pytest.raises(RecoveryError, match="UNCERTAIN"):
        await recovery.call("research", kind, 1, {}, never)
    never.assert_not_called()
    monkeypatch.setattr("harness.orchestrator.medical_recovery.executor_stopped", lambda executor: True)
    with pytest.raises(RecoveryError, match="UNCERTAIN"):
        await acquire(s.redis, wf, "new", resume=True)


@pytest.mark.asyncio
async def test_owner_concurrency_and_old_epoch(setup, monkeypatch):
    s = setup
    results = await asyncio.gather(acquire(s.redis, s.wf, "one"), acquire(s.redis, s.wf, "two"), return_exceptions=True)
    winners = [r for r in results if isinstance(r, WorkflowRecord)]
    assert len(winners) == 1
    old = winners[0]
    with pytest.raises(RecoveryError, match="BLOCKED"):
        await acquire(s.redis, old, "new", resume=True)  # current PID is alive
    monkeypatch.setattr("harness.orchestrator.medical_recovery.executor_stopped", lambda executor: True)
    # Concurrent WATCH protects a simultaneous race, independent of the OS proof fixture.
    outcomes = await asyncio.gather(acquire(s.redis, old, "new1", resume=True), acquire(s.redis, old, "new2", resume=True), return_exceptions=True)
    assert len([r for r in outcomes if isinstance(r, WorkflowRecord)]) == 1
    with pytest.raises(RecoveryError, match="BLOCKED"):
        await MedicalRecovery(s.redis, old).mutate(lambda data: data.update(report_hash="old"))
    with pytest.raises(Exception):
        await save_owned_workflow(s.redis, old)


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["missing", "corrupt", "expired", "hash", "run", "scope", "ledger_missing", "ledger_corrupt"])
async def test_corruption_fail_closed(setup, damage):
    from harness.orchestrator.evidence import EvidenceStore
    s = setup
    await s.run()
    wf = await s.read()
    if damage in {"missing", "corrupt", "hash"}:
        key = EvidenceStore.key(wf.tenant_id, wf.workflow_id)
        if damage == "missing":
            await s.redis.delete(key)
        elif damage == "corrupt":
            await s.redis.set(key, "{")
        else:
            raw = json.loads(await s.redis.get(key)); raw["documents"][0]["title"] = "changed"
            await s.redis.set(key, json.dumps(raw))
    elif damage == "expired":
        cp = decode(await s.redis.get(s.ck), wf.tenant_id, wf.workflow_id)
        cp["expires_at"] = (datetime.now(UTC)-timedelta(seconds=1)).isoformat()
        await s.redis.set(s.ck, seal(cp))
    elif damage == "run":
        await s.redis.set("harness:run:" + wf.research_run_id, "{}")
    elif damage == "scope":
        wf.tenant_id = "other"
    elif damage == "ledger_missing":
        await s.redis.delete(s.ck)
    else:
        await s.redis.set(s.ck, "{}")
    with pytest.raises(Exception):
        await MedicalRecovery(s.redis, wf).reusable(AgentRunner(s.redis, None))


@pytest.mark.asyncio
async def test_mcp_and_pubmed_nested_reservations(setup):
    from harness.orchestrator.medical_recovery import ACTIVE_RECOVERY
    from harness.orchestrator.evidence import EvidenceStore
    from harness.tools.pubmed_evidence import PubMedEvidenceTool
    from harness.tools.medical_mcp import MedicalMCPConnection
    s = setup
    wf = await acquire(s.redis, s.wf, "owner")
    recovery = MedicalRecovery(s.redis, wf)
    mcp = MedicalMCPConnection(AsyncMock())
    invoke = AsyncMock(return_value=ToolResult(data=json.dumps(dict(
        status="ok", records=[DOC], pmids=["1"], missing_pmids=[]))))
    mcp.tool = SimpleNamespace(execute=invoke)
    tool = PubMedEvidenceTool(EvidenceStore(s.redis), tenant_id=wf.tenant_id, workflow_id=wf.workflow_id, search_tool=mcp)
    ctx = SimpleNamespace(tenant_id=wf.tenant_id, metadata={"workflow_id": wf.workflow_id})
    token = ACTIVE_RECOVERY.set(recovery)
    try:
        result = await tool.execute(ctx, {"query": "mock", "max_results": 1})
        assert not result.is_error
        with pytest.raises(RecoveryError, match="BLOCKED"):
            await tool.execute(ctx, {"query": "mock", "max_results": 1})
    finally:
        ACTIVE_RECOVERY.reset(token)
    assert invoke.await_count == 1
    cp = await recovery.read()
    assert {op["kind"] for op in cp["operations"].values()} == {"pubmed", "mcp"}
    assert all(op["state"] == "completed" for op in cp["operations"].values())


@pytest.mark.asyncio
async def test_reservation_storage_failure_never_calls(setup, monkeypatch):
    s = setup
    wf = await acquire(s.redis, s.wf, "owner")
    recovery = MedicalRecovery(s.redis, wf)
    monkeypatch.setattr(recovery, "mutate", AsyncMock(side_effect=ConnectionError()))
    invoke = AsyncMock()
    with pytest.raises(ConnectionError):
        await recovery.call("review", "model", 1, {}, invoke)
    invoke.assert_not_called()


@pytest.mark.asyncio
async def test_submission_atomically_initializes_opt_in_checkpoint(setup):
    import fakeredis
    from rq import Queue
    from harness.orchestrator.research_workflow import submit_workflow
    r = fakeredis.FakeRedis()
    try:
        queue = Queue("isolated-recovery", connection=r)
        wf = submit_workflow(queue, "tenant", "key", "mock", mode="pubmed", include_analysis=True)
        cp_key = checkpoint_key(wf.tenant_id, wf.workflow_id)
        raw = r.get(cp_key)
        cp = decode(raw, wf.tenant_id, wf.workflow_id)
        assert wf.recovery_version == 1 and cp["recovery_owner"] is None
        assert cp["operations"] == {} and queue.job_ids == [wf.rq_job_id]
        again = submit_workflow(queue, "tenant", "key", "mock", mode="pubmed", include_analysis=True)
        assert again.workflow_id == wf.workflow_id and r.get(cp_key) == raw
        assert queue.job_ids == [wf.rq_job_id]
    finally:
        r.close()


@pytest.mark.asyncio
async def test_route_config_and_completed_checks(setup, monkeypatch):
    s = setup
    await s.run()
    assert (await s.run(resume=True))["status"] == "COMPLETED"
    assert s.calls == ["research", "review", "analysis"]
    monkeypatch.setenv("DEEPSEEK_MODELS", "different")
    with pytest.raises(RecoveryError, match="BLOCKED"):
        await s.run(resume=True)


@pytest.mark.asyncio
async def test_saved_unbound_bundle_verified_without_retrieval(setup, monkeypatch):
    from harness.orchestrator.evidence import EvidenceStore
    s = setup
    await s.run()
    wf = await s.read()
    cp = decode(await s.redis.get(s.ck), wf.tenant_id, wf.workflow_id)
    # Isolated fixture represents a crash after retrieval committed, before publish.
    cp.update(nodes={}, evidence_reference=None, evidence_content_hash=None)
    wf.evidence_reference = None
    await s.redis.set(s.ck, seal(cp))
    original = EvidenceStore.load_bundle
    verified = []
    async def load(self, **kwargs):
        result = await original(self, **kwargs)
        verified.append(result.evidence_bundle_id)
        return result
    monkeypatch.setattr(EvidenceStore, "load_bundle", load)
    with pytest.raises(RecoveryError, match="BLOCKED"):
        await MedicalRecovery(s.redis, wf).reusable(AgentRunner(s.redis, None))
    assert len(verified) == 1 and len(s.searches) == 1


def test_process_probe_fail_closed(monkeypatch):
    import socket
    import harness.orchestrator.medical_recovery as recovery
    if recovery.os.name != "nt":
        pytest.skip("Windows process probe")
    monkeypatch.setattr(recovery.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=2))
    assert not recovery.executor_stopped(dict(host=socket.gethostname(), pid=123))
    assert not recovery.executor_stopped(dict(host="different-host", pid=123))


@pytest.mark.asyncio
async def test_unknown_recovery_version_cannot_fall_back(setup):
    s = setup
    s.wf.recovery_version = 2
    await s.redis.set(s.wk, s.wf.model_dump_json())
    with pytest.raises(RecoveryError, match="BLOCKED"):
        await s.run()
    assert not s.calls and not s.searches
