"""Synthetic prices, FakeRedis WATCH, real Worker/Router gates; no external I/O."""
import asyncio
import json
from dataclasses import asdict
from unittest.mock import AsyncMock

import pytest

from tests.unit.test_medical_recovery import setup, offline
from harness.orchestrator.medical_recovery import acquire, MedicalRecovery, initial_checkpoint, seal, digest
from harness.orchestrator.review_regeneration import ReviewRegenerationGovernance
from harness.core.context import LLMResponse

POLICY = dict(provider="mock", model="mock", price_source="synthetic-test-only",
              valid_until="2099-01-01T00:00:00+00:00", input_nusd=1, output_nusd=2,
              workflow_nusd=10000000, extra_nusd=1000000, max_input_tokens=100000,
              max_output_tokens=10000, max_requests=100)
REQUEST = dict(args=[[{"role":"user", "content":"fixed"}]],
               kwargs=dict(system="fixed",tools=None,max_tokens=100), provider="mock",model="mock")


async def prepare(state, monkeypatch, **policy):
    monkeypatch.setenv("HARNESS_REVIEW_STRUCTURED_OUTPUT", "1")
    monkeypatch.setenv("HARNESS_REVIEW_STRUCTURED_REGENERATION", "1")
    monkeypatch.setenv("HARNESS_REVIEW_REGEN_BUDGET", json.dumps({**POLICY, **policy}))
    await state.redis.set(state.ck, seal(initial_checkpoint(state.wf)))
    wf = await acquire(state.redis, state.wf, "test-owner")
    recovery = MedicalRecovery(state.redis, wf)
    gov = ReviewRegenerationGovernance(recovery, {**POLICY, **policy})
    recovery.model_governance = gov
    generation = await gov.allocate("review")
    response = LLMResponse(content="bad json", input_tokens=10, output_tokens=5,provider="mock",model="mock")
    await recovery.call("review", "model", generation, REQUEST, AsyncMock(return_value=response))
    parent = digest([wf.workflow_id, "review", "model", generation])
    return gov, recovery, parent


@pytest.mark.asyncio
@pytest.mark.parametrize("workers", [1,2,8])
async def test_atomic_shared_allowance(setup, monkeypatch, workers):
    gov, recovery, parent = await prepare(setup, monkeypatch)
    results = await asyncio.gather(*(gov.claim(parent, i, REQUEST, "hash") for i in range(workers)), return_exceptions=True)
    winners = [r for r in results if isinstance(r,dict)]
    assert len(winners) == 1
    with pytest.raises(Exception):
        await gov.claim(parent, 99, REQUEST, "hash")
    grant = winners[0]
    assert grant["generation"] == 2 and grant["operation_id"] != parent
    data = await recovery.read()
    assert grant["operation_id"] in data["model_budget"]["entries"]
    # Reconstructed owner object cannot renew the allowance after a crash.
    restarted = ReviewRegenerationGovernance(MedicalRecovery(setup.redis,recovery.workflow), POLICY)
    with pytest.raises(Exception):
        await restarted.claim(parent, 1, REQUEST, "hash")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["normal","missing_usage","timeout","b10_failure","schema_failure"])
async def test_call_settlement(setup, monkeypatch, kind):
    gov, recovery, parent = await prepare(setup, monkeypatch)
    grant = await gov.claim(parent,1,REQUEST,"hash")
    response = LLMResponse(content="{}", input_tokens=0 if kind=="missing_usage" else 10,output_tokens=5)
    send = AsyncMock(return_value=response, side_effect=TimeoutError() if kind=="timeout" else None)
    if kind=="b10_failure":
        # Fencing failure after money reservation must not reach invoke.
        recovery.owner = "wrong-owner"
    try:
        await recovery.call("review","model",grant["generation"],REQUEST,send)
    except Exception as exc:
        if kind=="b10_failure":
            assert send.await_count == 0
            return
        await gov.failed(exc)
    if kind=="schema_failure":
        await gov.finish("failed","INVALID_REVIEW_SCHEMA")
    data = await recovery.read()
    entry = data["model_budget"]["entries"][grant["operation_id"]]
    if kind in {"normal","schema_failure"}:
        assert entry["actual_nusd"] == 20 and entry["charged_nusd"] == 20
        assert entry["released_nusd"] > 0
    else:
        assert entry["actual_nusd"] is None and entry["charged_nusd"] == entry["reserved_nusd"]
    assert data["review_regeneration"]["state"] == ({"timeout":"UNCERTAIN","schema_failure":"FAILED"}.get(kind,"COMPLETED"))
    with pytest.raises(Exception):
        await gov.claim(parent,2,REQUEST,"hash")


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["extra_nusd","workflow_nusd","max_requests"])
async def test_budget_denial(setup, monkeypatch, limit):
    gov, recovery, parent = await prepare(setup,monkeypatch)
    # Match policy in stored budget to isolate admission limits (test state only).
    gov.policy = {**POLICY, limit:1}
    await recovery.mutate(lambda d: d["model_budget"].update(policy_hash=digest(gov.policy)))
    with pytest.raises(Exception):
        await gov.claim(parent,1,REQUEST,"hash")
    assert (await recovery.read())["review_regeneration"]["state"] == "NOT_ADMITTED"


@pytest.mark.asyncio
async def test_configuration_change(setup,monkeypatch):
    gov, _, parent = await prepare(setup,monkeypatch)
    monkeypatch.setenv("HARNESS_REVIEW_STRUCTURED_OUTPUT","0")
    with pytest.raises(Exception):
        await gov.claim(parent,1,REQUEST,"hash")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["reserved_resume", "redis_unavailable", "completion_write"])
async def test_persistence_failure_never_replays(setup, monkeypatch, failure):
    gov, recovery, parent = await prepare(setup, monkeypatch)
    grant = await gov.claim(parent, 1, REQUEST, "hash")
    send = AsyncMock(return_value=LLMResponse(content="{}", input_tokens=10, output_tokens=5))
    if failure == "reserved_resume":
        with pytest.raises(Exception, match="UNCERTAIN"):
            await acquire(setup.redis, recovery.workflow, "replacement", resume=True)
        assert send.await_count == 0
        return
    original = recovery.mutate
    async def fail_write(change):
        if failure == "redis_unavailable" or change.__name__ == "finish":
            raise ConnectionError("isolated storage fault")
        return await original(change)
    monkeypatch.setattr(recovery, "mutate", fail_write)
    with pytest.raises(ConnectionError):
        await recovery.call("review", "model", grant["generation"], REQUEST, send)
    assert send.await_count == (1 if failure == "completion_write" else 0)
    monkeypatch.setattr(recovery, "mutate", original)
    with pytest.raises(Exception):
        await gov.claim(parent, 2, REQUEST, "hash")
    entry = (await recovery.read())["model_budget"]["entries"][grant["operation_id"]]
    assert entry["charged_nusd"] == entry["reserved_nusd"]


@pytest.mark.asyncio
@pytest.mark.parametrize("second", ["valid","invalid","pmid","tool","timeout","claim","citation","rejected","clarification","safety"])
async def test_worker_router_regeneration(setup,monkeypatch,second):
    from harness.orchestrator.medical_call_controls import configuration
    from harness.core.context import ToolCall
    import harness.llm.factory as factory
    monkeypatch.setenv("HARNESS_REVIEW_STRUCTURED_OUTPUT","1")
    monkeypatch.setenv("HARNESS_REVIEW_STRUCTURED_REGENERATION","1")
    monkeypatch.setenv("HARNESS_REVIEW_REGEN_BUDGET",json.dumps(POLICY))
    monkeypatch.setenv("HARNESS_MEDICAL_CALL_CONTROLS","1")
    setup.wf.call_controls = configuration()
    await setup.redis.set(setup.wk,setup.wf.model_dump_json())
    await setup.redis.set(setup.ck,seal(initial_checkpoint(setup.wf)))
    original = factory.build_router
    attempts=[]
    if second == 'safety':
        from harness.workers import research_workflow_job as worker
        from types import SimpleNamespace
        build_agent = worker._build_agent
        def safety_agent(*args, **kwargs):
            agent = build_agent(*args, **kwargs)
            if agent.agent_type == 'review':
                async def check(value):
                    return SimpleNamespace(blocked=value.get('content') == 'BLOCK_ME')
                agent._safety_pipeline.check_output = check
            return agent
        monkeypatch.setattr(worker, '_build_agent', safety_agent)
    def build(cfg):
        router=original(cfg)
        provider=router._config.providers[0].provider
        complete=provider.complete
        async def call(messages,**kw):
            response=await complete(messages,**kw)
            if 'You are the Review Agent.' in kw['system']:
                attempts.append(kw)
                if len(attempts)==1 or second=='invalid':
                    response.content='not json'
                elif second=='pmid':
                    response.content=response.content.replace('"1"','"999"')
                elif second=='tool':
                    response.tool_calls=[ToolCall('x','pubmed_evidence',{})]
                elif second=='timeout':
                    raise TimeoutError()
                elif second=='safety':
                    response.content='BLOCK_ME'
                elif second in {'claim','citation','rejected','clarification'}:
                    data=json.loads(response.content)
                    issue=dict(pmid='1',claim_id='1:1',claim='Limited evidence.',reason='Concern',evidence=None)
                    if second=='claim':issue['claim']='invented'
                    if second=='citation':issue['evidence']='invented quote'
                    field={'rejected':'blocking_issues','clarification':'needs_clarification'}.get(second,'non_blocking_notes')
                    data[field]=[issue]
                    response.content=json.dumps(data)
            return response
        provider.complete=call
        return router
    monkeypatch.setattr(factory,'build_router',build)
    if second == "valid":
        await setup.run()
    else:
        with pytest.raises(RuntimeError):
            await setup.run()
    wf=await setup.read()
    assert len(attempts)==2
    assert len(setup.searches)==1
    assert all(a['tools'] is None for a in attempts)
    data=json.loads(await setup.redis.get(setup.ck))
    # Read through the production decoder rather than trust envelope layout.
    from harness.orchestrator.medical_recovery import decode
    data=decode(await setup.redis.get(setup.ck),wf.tenant_id,wf.workflow_id)
    grant=data['review_regeneration']
    assert grant['operation_id'] != grant['parent_operation_id']
    assert grant['operation_id'] in data['operations']
    assert (wf.status=='completed') == (second=='valid')
    if second=='valid':
        assert grant['business_status']=='approved'
        old_calls, old_searches = len(setup.calls), len(setup.searches)
        await setup.run(resume=True)
        assert len(setup.calls) == old_calls and len(setup.searches) == old_searches
