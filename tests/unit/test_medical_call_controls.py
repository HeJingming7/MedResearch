"""B11 offline tests: FakeRedis transactions and MockTransport only."""
import asyncio
import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from harness.core.context import LLMResponse
from harness.orchestrator.medical_call_controls import (
    ACTIVE_CONTROLS, ControlDenied, ControlUncertain, ControlStopped, MedicalCallControls, _unpack, configuration)
from tests.unit.test_medical_recovery import setup, offline


def config(**kw):
    return dict(version=1, requests=3, window=60, failures=2, cooldown=60,
                probe_timeout=60, output_tokens=10000, cache_ttl=60, **kw)


def control(redis, tenant="a", workflow="w", **kw):
    cfg = config()
    cfg.update(kw)
    return MedicalCallControls(redis, tenant, workflow, cfg)


@pytest.mark.asyncio
async def test_changed_controls_config_cache_miss(redis_client):
    c = control(redis_client)
    identity = {"protocol": "v1", "evidence_hash": "same"}
    response = LLMResponse(content="validated", model="mock", provider="mock")
    await c.cache_put(identity, response)
    assert await c.cache_get(identity) == asdict(response)
    assert await control(redis_client, requests=4).cache_get(identity) is None


@pytest.mark.asyncio
async def test_stale_failed_probe_cannot_reopen_recovered_breaker(redis_client):
    c = control(redis_client, requests=100, failures=1)
    clock = [1000.0]
    c.now = AsyncMock(side_effect=lambda: clock[0])
    with pytest.raises(httpx.ConnectError):
        await c.execute("test", "trip", AsyncMock(side_effect=httpx.ConnectError("synthetic")))
    clock[0] += 61
    old = await c.admit("test", "old")
    await c.mark("test", old, "sending")
    clock[0] += 61
    with pytest.raises(ControlDenied):
        await c.admit("test", "expire")
    clock[0] += 61
    await c.execute("test", "new", AsyncMock(return_value="ok"))
    await c.mark("test", old, "uncertain", failure=True)
    state = _unpack(await redis_client.get(c.key("test")))
    assert state["open_until"] == 0
    assert state["failures"] == 0
    assert state["operations"][old]["state"] == "uncertain"


@pytest.mark.asyncio
async def test_concurrent_workers_quota(redis_client):
    calls = []
    async def invoke():
        calls.append(1)
    results = await asyncio.gather(*(control(redis_client, workflow=str(i)).execute(
        "model:mock", "one", invoke) for i in range(12)), return_exceptions=True)
    assert len(calls) == 3
    assert sum(isinstance(r, ControlDenied) for r in results) == 9
    state = _unpack(await redis_client.get(control(redis_client).key("model:mock")))
    assert sum(o["state"] == "not_sent" for o in state["operations"].values()) == 9


@pytest.mark.asyncio
async def test_breaker_half_open_competition_and_dead_probe(redis_client):
    c = control(redis_client, requests=100)
    clock = [1000.0]
    c.now = AsyncMock(side_effect=lambda: clock[0])
    async def fail():
        raise httpx.ConnectError("synthetic")
    for n in range(2):
        with pytest.raises(httpx.ConnectError):
            await c.execute("http:test", str(n), fail)
    with pytest.raises(ControlDenied, match="CIRCUIT_OPEN"):
        await c.admit("http:test", "closed")
    clock[0] += 61
    values = await asyncio.gather(*(c.admit("http:test", f"probe{i}") for i in range(10)), return_exceptions=True)
    assert sum(isinstance(v, str) for v in values) == 1
    clock[0] += 61
    with pytest.raises(ControlDenied):
        await c.admit("http:test", "dead-probe")
    clock[0] += 61
    await c.execute("http:test", "recovered", AsyncMock(return_value="ok"))
    assert _unpack(await redis_client.get(c.key("http:test")))["open_until"] == 0


@pytest.mark.asyncio
async def test_local_validation_not_breaker_failure(redis_client):
    c = control(redis_client)
    with pytest.raises(ValueError):
        await c.execute("model:mock", "one", AsyncMock(side_effect=ValueError("invalid")))
    assert _unpack(await redis_client.get(c.key("model:mock")))["failures"] == 0


@pytest.mark.asyncio
async def test_exact_cache_isolation_version_expiry_corruption(redis_client):
    c = control(redis_client)
    identity = dict(agent="research", provider="mock", model="mock", system="s", messages=[],
                    params={}, evidence_hash="h1", protocol="v1")
    response = LLMResponse(content='{"analyses": []}', model="mock", provider="mock")
    await c.cache_put(identity, response)
    assert await c.cache_get(identity) == asdict(response)
    assert await control(redis_client, tenant="b").cache_get(identity) is None
    assert await c.cache_get({**identity, "evidence_hash": "h2"}) is None
    assert await c.cache_get({**identity, "model": "other"}) is None
    original = c.now
    now = await c.now()
    c.now = AsyncMock(return_value=now + 61)
    assert await c.cache_get(identity) is None
    c.now = original
    await redis_client.set(c.cache_key(identity), '{"invalid": true}')
    assert await c.cache_get(identity) is None


@pytest.mark.asyncio
async def test_redis_failure_and_reservation_failure_never_send(redis_client):
    c = control(redis_client)
    invoke = AsyncMock()
    async def refuse(send):
        raise ControlDenied("B10_REFUSED")
    with pytest.raises(ControlDenied):
        await c.execute("model:mock", "one", invoke, reserve=refuse)
    invoke.assert_not_called()
    op = _unpack(await redis_client.get(c.key("model:mock")))["operations"][c.operation("one")]
    assert op["state"] == "not_sent"
    c.redis = SimpleNamespace(pipeline=lambda **kw: (_ for _ in ()).throw(OSError("offline")))
    with pytest.raises(ControlDenied, match="STORE"):
        await c.execute("model:mock", "two", invoke)
    invoke.assert_not_called()


@pytest.mark.asyncio
async def test_pubmed_counts_two_http_not_one_tool(redis_client):
    from harness.tools.pubmed import PubMedSearchTool
    calls = []
    async def handler(request):
        calls.append(request.url.path)
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["1"]}})
        return httpx.Response(200, text='<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID><Article><ArticleTitle>Title</ArticleTitle></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>')
    c = control(redis_client)
    token = ACTIVE_CONTROLS.set(c)
    try:
        result = await PubMedSearchTool(transport=httpx.MockTransport(handler)).search("test", 1)
    finally:
        ACTIVE_CONTROLS.reset(token)
    assert len(calls) == result.data["request_count"] == 2
    assert await c.http_outcome() == ["completed", "completed"]


@pytest.mark.asyncio
async def test_pubmed_second_denial_is_not_wholly_not_sent(redis_client):
    from harness.tools.pubmed import PubMedSearchTool
    calls = []
    async def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"esearchresult": {"idlist": ["1"]}})
    c = control(redis_client, requests=1)
    token = ACTIVE_CONTROLS.set(c)
    try:
        with pytest.raises(ControlStopped):
            await PubMedSearchTool(transport=httpx.MockTransport(handler)).search("test", 1)
    finally:
        ACTIVE_CONTROLS.reset(token)
    assert len(calls) == 1
    assert await c.http_outcome() == ["completed", "not_sent"]


async def enable(s, monkeypatch):
    from harness.orchestrator.medical_recovery import initial_checkpoint, seal
    monkeypatch.setenv("HARNESS_MEDICAL_CALL_CONTROLS", "1")
    s.wf.call_controls = configuration()
    await s.redis.set(s.wk, s.wf.model_dump_json())
    await s.redis.set(s.ck, seal(initial_checkpoint(s.wf)))


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_mode", [False, True])
async def test_native_three_agent_job_and_completed_recovery(setup, monkeypatch, tool_mode):
    s = setup
    monkeypatch.setenv("HARNESS_RESEARCH_TOOL_CALLING", "1" if tool_mode else "0")
    await enable(s, monkeypatch)
    await s.run()
    wf = await s.read()
    assert wf.status == "completed", wf.model_dump()
    expected = (["select"] if tool_mode else []) + ["research", "review", "analysis"]
    assert s.calls == expected
    await s.run(resume=True)
    assert s.calls == expected
    assert "cache" not in wf.evidence_progress["research"]  # recovery deliberately disables cache


@pytest.mark.asyncio
async def test_model_timeout_no_router_retry(setup, monkeypatch):
    s = setup
    await enable(s, monkeypatch)
    s.fail = "research"
    with pytest.raises(RuntimeError, match="UNCERTAIN"):
        await s.run()
    assert s.calls == ["research"]
    from harness.orchestrator.medical_recovery import decode
    cp = decode(await s.redis.get(s.ck), s.wf.tenant_id, s.wf.workflow_id)
    assert any(op["state"] == "uncertain" for op in cp["operations"].values())
    assert (await s.read()).status != "completed"


@pytest.mark.asyncio
async def test_api_worker_config_mismatch(setup, monkeypatch):
    s = setup
    monkeypatch.setenv("HARNESS_MEDICAL_CALL_CONTROLS", "1")
    with pytest.raises(ControlDenied, match="CONFIG_MISMATCH"):
        await s.run()
    assert not s.calls and not s.searches


@pytest.mark.asyncio
async def test_b10_preexisting_reservation_precedes_send(setup, monkeypatch):
    from harness.orchestrator.medical_recovery import MedicalRecovery, acquire, RecoveryError
    s = setup
    await enable(s, monkeypatch)
    wf = await acquire(s.redis, s.wf, "owner")
    recovery = MedicalRecovery(s.redis, wf)
    with pytest.raises(TimeoutError):
        await recovery.call("research", "model", 1, {}, AsyncMock(side_effect=TimeoutError()))
    with pytest.raises(RecoveryError, match="UNCERTAIN"):
        await recovery.check_operation("research", "model", 1)
    assert not s.calls


@pytest.mark.asyncio
async def test_b10_explicit_pre_send_rejection_not_uncertain(setup, monkeypatch):
    from harness.orchestrator.medical_recovery import MedicalRecovery, acquire
    s = setup
    await enable(s, monkeypatch)
    wf = await acquire(s.redis, s.wf, "owner")
    recovery = MedicalRecovery(s.redis, wf)
    with pytest.raises(ControlDenied):
        await recovery.call("research", "pubmed", 1, {}, AsyncMock(side_effect=ControlDenied("RATE_LIMITED")))
    data = await recovery.read()
    assert list(data["operations"].values())[0]["state"] == "not_sent"


def test_disabled_configuration(monkeypatch):
    monkeypatch.delenv("HARNESS_MEDICAL_CALL_CONTROLS", raising=False)
    assert configuration() is None


@pytest.mark.asyncio
async def test_controlled_non_recovery_research_validated_cache(setup, monkeypatch):
    s = setup
    await enable(s, monkeypatch)
    s.wf.recovery_version = None
    monkeypatch.setenv("HARNESS_MEDICAL_RECOVERY", "0")
    await s.redis.set(s.wk, s.wf.model_dump_json())
    await s.run()
    wf = await s.read()
    assert wf.status == "completed", wf.model_dump()
    assert wf.evidence_progress["research"]["cache"][0]["state"] == "validated_cache_write"
    keys = await s.redis.keys("harness:medical_exact:v1:*")
    assert len(keys) == 1
    assert 0 < await s.redis.ttl(keys[0]) <= 3600
    assert "cache" not in wf.evidence_progress["review"]
    # Replay only the response-processing function against the same trusted
    # snapshot, not the Job or a real retrieval. Verify the cache does not skip
    # production schema/title/quote validation.
    from harness.agents.pubmed_workflow import complete_evidence
    from harness.orchestrator.evidence import EvidenceStore
    from harness.core.context import AgentContext, ToolResult
    from harness.orchestrator.medical_call_controls import _pack
    stored = _unpack(await s.redis.get(keys[0]))
    controls = MedicalCallControls(s.redis, wf.tenant_id, wf.workflow_id, wf.call_controls)
    agent = SimpleNamespace(agent_type="research", _medical_controls=controls, _medical_cache_allowed=True,
        _medical_cache_route=stored["identity"]["route"], _safety_pipeline=None,
        _check_cancelled=AsyncMock(), _check_cost_budget=AsyncMock(), _emit_event=AsyncMock(),
        _llm_router=SimpleNamespace(complete=AsyncMock(side_effect=AssertionError("must hit cache"))),
        _tool_registry=SimpleNamespace(execute=AsyncMock(return_value=ToolResult(data={"evidence_reference": wf.evidence_reference}))),
        _pubmed_binding=dict(store=EvidenceStore(s.redis), tenant_id=wf.tenant_id, workflow_id=wf.workflow_id,
                            persist=AsyncMock(), publish=AsyncMock()))
    ctx = AgentContext.create(wf.tenant_id, "research", "mock", None, None, max_tokens=24000,
                              metadata=dict(workflow_id=wf.workflow_id, query="mock", max_results=1))
    response = await complete_evidence(agent, ctx)
    output = json.loads(response.content)
    assert not output["error"] and output["cache"][0]["state"] == "cache_reused"
    assert response.cached and response.input_tokens == response.output_tokens == 0
    invalid = json.loads(stored["response"]["content"])
    invalid["analyses"][0]["quote"] = "fabricated quote"
    stored["response"]["content"] = json.dumps(invalid)
    await s.redis.set(keys[0], _pack(stored))
    response = await complete_evidence(agent, ctx)
    assert json.loads(response.content)["error"] == "CITATION_MISMATCH"
    agent._llm_router.complete.assert_not_called()


@pytest.mark.asyncio
async def test_mcp_logical_and_http_are_separate(redis_client):
    from harness.tools.medical_mcp import MedicalMCPConnection
    from harness.core.context import ToolResult
    from tests.unit.test_research_tool_calling import DOC
    c = control(redis_client)
    connection = MedicalMCPConnection(AsyncMock())
    async def execute(ctx, args):
        for endpoint in ("esearch.fcgi", "efetch.fcgi"):
            await c.execute("http:ncbi:pubmed", "pubmed:" + endpoint, AsyncMock(return_value=b"ok"))
        return ToolResult(data=json.dumps(dict(status="ok", records=[DOC], pmids=["1"], missing_pmids=[])))
    connection.tool = SimpleNamespace(execute=execute)
    token = ACTIVE_CONTROLS.set(c)
    try:
        result = await connection.execute(None, {"query": "test", "max_results": 1})
    finally:
        ACTIVE_CONTROLS.reset(token)
    assert not result.is_error, result.error
    assert len(await c.http_outcome()) == 2
    logical = _unpack(await redis_client.get(c.key("logical:mcp:pubmed")))
    assert len(logical["operations"]) == 1
    assert connection.state["executions"] == 1


@pytest.mark.asyncio
async def test_mcp_child_config_is_trusted_not_tool_arguments(redis_client):
    from harness.tools.medical_mcp import local_config
    c = control(redis_client)
    c.redis_url = "redis://127.0.0.1:1/15"  # never connected
    token = ACTIVE_CONTROLS.set(c)
    try:
        cfg = local_config()
    finally:
        ACTIVE_CONTROLS.reset(token)
    binding = json.loads(cfg.env["HARNESS_MEDICAL_CONTROL_CHILD"])
    assert binding["tenant"] == "a" and binding["workflow"] == "w"
    assert not cfg.inherit_env


@pytest.mark.asyncio
async def test_model_error_cannot_fallback_or_resend(redis_client):
    c = control(redis_client)
    invoke = AsyncMock(side_effect=TimeoutError())
    with pytest.raises(TimeoutError):
        await c.execute("model:mock", "research:model:1", invoke)
    with pytest.raises(ControlDenied, match="ALREADY_ATTEMPTED"):
        await c.execute("model:mock", "research:model:1", invoke)
    assert invoke.call_count == 1


@pytest.mark.asyncio
async def test_shared_state_corruption_fail_closed(redis_client):
    c = control(redis_client)
    await redis_client.set(c.key("model:mock"), "broken")
    invoke = AsyncMock()
    with pytest.raises(ControlDenied, match="STORE"):
        await c.execute("model:mock", "one", invoke)
    invoke.assert_not_called()


@pytest.mark.asyncio
async def test_late_success_does_not_close_newly_opened_breaker(redis_client):
    c = control(redis_client, requests=100, failures=1)
    late = await c.admit("model:mock", "late")
    await c.mark("model:mock", late, "sending")
    failed = await c.admit("model:mock", "failed")
    await c.mark("model:mock", failed, "uncertain", failure=True)
    await c.mark("model:mock", late, "completed")
    with pytest.raises(ControlDenied, match="CIRCUIT_OPEN"):
        await c.admit("model:mock", "must-not-send")


@pytest.mark.asyncio
async def test_expired_admission_cannot_send_after_reservation_delay(redis_client):
    c = control(redis_client)
    clock = [1000.0]
    c.now = AsyncMock(side_effect=lambda: clock[0])
    async def delayed_reservation(send):
        clock[0] += 61
        return await send()
    invoke = AsyncMock()
    with pytest.raises(ControlDenied, match="ADMISSION_EXPIRED"):
        await c.execute("model:mock", "one", invoke, reserve=delayed_reservation)
    invoke.assert_not_called()
    assert _unpack(await redis_client.get(c.key("model:mock")))["operations"][c.operation("one")]["state"] == "not_sent"


@pytest.mark.asyncio
async def test_controlled_job_disables_remote_health_and_sdk_retries(setup, monkeypatch):
    from harness.llm.openai_provider import OpenAIProvider
    from harness.llm.router import LLMRouter
    s = setup
    await enable(s, monkeypatch)
    original_factory = __import__("harness.llm.factory", fromlist=["build_router"]).build_router
    base_router = original_factory(None)
    mock_complete = base_router._config.providers[0].provider.complete
    providers = []
    def router(cfg):
        provider = OpenAIProvider(api_key="offline-placeholder", model="mock", max_retries=7)
        provider._client = SimpleNamespace(max_retries=7)
        provider.health_check = AsyncMock(side_effect=AssertionError("remote health forbidden"))
        async def complete(*args, **kwargs):
            assert provider._max_retries == provider._client.max_retries == 0
            return await mock_complete(*args, **kwargs)
        provider.complete = complete
        providers.append(provider)
        result = LLMRouter()
        result.register(provider)
        return result
    monkeypatch.setattr("harness.llm.factory.build_router", router)
    await s.run()
    assert len(providers) == 3 and (await s.read()).status == "completed"
    assert s.calls == ["research", "review", "analysis"]


@pytest.mark.asyncio
async def test_fallback_configuration_rejected_before_any_send(setup, monkeypatch):
    from harness.llm.router import LLMRouter
    s = setup
    await enable(s, monkeypatch)
    sends = AsyncMock(side_effect=AssertionError("no sends"))
    def router(cfg):
        r = LLMRouter()
        for name in ("one", "two"):
            r.register(SimpleNamespace(provider_name="mock", model=name, complete=sends))
        return r
    monkeypatch.setattr("harness.llm.factory.build_router", router)
    with pytest.raises(RuntimeError):
        await s.run()
    sends.assert_not_called()
