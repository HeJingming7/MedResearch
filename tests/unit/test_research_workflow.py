"""Offline integration of real agents, factory, runner and scheduler (mock LLM)."""

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harness.agents.research_workflow import (
    ResearchAgent, ReviewAgent, build_research_review_plan,
)
from harness.core.context import AgentContext, LLMResponse, ToolCall
from harness.core.errors import ToolError
from harness.orchestrator.runner import AgentRunner
from harness.orchestrator.scheduler import Scheduler
from harness.workers.agent_worker import _build_agent, build_agent_factory, process_run_job_async


@pytest.fixture
def offline(monkeypatch, tmp_path, redis_client):
    cfg = SimpleNamespace(
        redis_url="redis://localhost:6379/0", cost_budget_usd_per_tenant=10,
        enforce_cost_budget=False, sandbox_session_reuse=False,
        workspace_base_path=str(tmp_path), sql_connection_string="",
    )
    monkeypatch.setattr("harness.core.config.get_config", lambda: cfg)
    monkeypatch.setattr("harness.agents.base._LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr("harness.observability.trace_recorder.TraceRecorder.create",
                        lambda **kwargs: None)
    monkeypatch.setattr("redis.asyncio.from_url", lambda *args, **kwargs: redis_client)
    return cfg


@pytest.mark.asyncio
@pytest.mark.parametrize("finding", ["limited benefit", "no demonstrated benefit"])
async def test_real_dag_handoff(offline, monkeypatch, redis_client, tmp_path, finding):
    calls = []
    research_output = f"SIMULATED: SIM-001 n=40; {finding}; small sample; SIM-002 confounding."

    async def complete(**kwargs):
        assert kwargs["tools"] is None
        calls.append(kwargs)
        if "You are the Research Agent." in kwargs["system"]:
            assert "SIM-001" in kwargs["messages"][0]["content"]
            output = research_output
        else:
            assert "You are the Review Agent." in kwargs["system"]
            # Compute the review from the received predecessor, not a fixed answer.
            received = kwargs["messages"][0]["content"].split("[Output from research]: ", 1)[1]
            assert received == research_output
            output = "SIMULATED review of: " + received + " Causality is not established."
        return LLMResponse(content=output, input_tokens=11, output_tokens=7,
                           model="offline-mock", provider="mock")

    monkeypatch.setattr("harness.llm.factory.build_router",
                        lambda cfg: SimpleNamespace(complete=complete))
    runner = AgentRunner(redis_client, build_agent_factory(offline), str(tmp_path))
    results = await Scheduler(runner, max_retries=0).execute_plan(
        build_research_review_plan(), "offline-test")
    assert len(calls) == 2
    assert results["research"].run_id != results["review"].run_id
    assert research_output in results["review"].output
    records = [await runner.get_run(results[name].run_id) for name in ("research", "review")]
    assert [record.agent_type for record in records] == ["research", "review"]
    assert records[0].completed_at <= records[1].started_at
    assert records[1].metadata["predecessor_research_output"] == research_output
    for record in records:
        assert record.status == "completed"
        assert record.result["tokens"] == 18
        assert record.result["tool_calls"] == 0
        assert record.result["steps"] == 1
        events = await redis_client.xrange(f"harness:events:{record.run_id}")
        assert any(fields["event_type"] == "started" for _, fields in events)
        assert any(fields["event_type"] == "llm_call" for _, fields in events)
    print(json.dumps({name: {"run_id": value.run_id, "tokens": value.tokens,
                            "tool_calls": value.tool_calls, "success": value.success}
                      for name, value in results.items()}))


@pytest.mark.asyncio
async def test_research_failure_blocks_review(offline, monkeypatch, redis_client, tmp_path):
    router = SimpleNamespace(complete=AsyncMock(side_effect=RuntimeError("mock research failure")))
    monkeypatch.setattr("harness.llm.factory.build_router", lambda cfg: router)
    runner = AgentRunner(redis_client, build_agent_factory(offline), str(tmp_path))
    results = await Scheduler(runner, max_retries=0).execute_plan(
        build_research_review_plan(), "offline-test")
    assert not results["research"].success
    assert not results["review"].success
    assert "Skipped: dependency" in results["review"].error_message
    records = await runner.list_runs("offline-test")
    assert len(records) == 1
    assert records[0].agent_type == "research" and records[0].status == "failed"
    router.complete.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type,expected", [("research", ResearchAgent), ("review", ReviewAgent)])
async def test_no_tools_even_with_sql_config(offline, monkeypatch, redis_client, tmp_path,
                                           agent_type, expected):
    monkeypatch.setattr("harness.llm.factory.build_router", lambda cfg: None)
    agent = _build_agent(agent_type, offline, {"sql_connection_string": "unused"}, redis_client)
    assert isinstance(agent, expected)
    assert agent._tool_registry.list_tools() == []
    assert agent._tool_registry._safety_pipeline is agent._safety_pipeline
    ctx = AgentContext(run_id="blocked-test", memory=None, tenant_id="offline-test", agent_type=agent_type,
                       task="simulated", workspace_path=tmp_path)
    for name in ("run_code", "write_file", "apply_patch", "read_file"):
        with pytest.raises(ToolError):
            await agent._tool_registry.execute(ctx, ToolCall(id="blocked", name=name, args={}))


def test_fresh_worker_process_registration():
    # No parent registry or config inherited; patches prevent .env/network access.
    script = '''
from types import SimpleNamespace
from unittest.mock import patch
from harness.workers.agent_worker import _build_agent, _AGENT_REGISTRY
assert "research" not in _AGENT_REGISTRY
cfg = SimpleNamespace(redis_url="redis://localhost:6379/0", cost_budget_usd_per_tenant=10,
                      enforce_cost_budget=False, sql_connection_string="")
with patch("harness.llm.factory.build_router", return_value=None), patch(
    "harness.observability.trace_recorder.TraceRecorder.create", return_value=None):
    for name in ("research", "review"):
        agent = _build_agent(name, cfg)
        assert agent.agent_type == name
        assert not agent._tool_registry.list_tools()
print("fresh worker factory: research/review registered; tools=0")
'''
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                            timeout=30)
    assert result.returncode == 0, result.stderr
    print(result.stdout.strip())


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", ["research", "review"])
async def test_worker_job_routes_new_agents(offline, monkeypatch, redis_client, tmp_path, agent_type):
    async def complete(**kwargs):
        assert f"You are the {agent_type.title()} Agent." in kwargs["system"]
        assert kwargs["tools"] is None
        return LLMResponse(content="SIMULATED worker smoke", input_tokens=3, output_tokens=2)

    monkeypatch.setattr("harness.llm.factory.build_router",
                        lambda cfg: SimpleNamespace(complete=complete))
    runner = AgentRunner(redis_client, build_agent_factory(offline), str(tmp_path))
    record = await runner.create_run("offline-test", agent_type, "SIMULATED worker smoke")
    await process_run_job_async(record.run_id)
    updated = await runner.get_run(record.run_id)
    assert updated.status == "completed"
    assert updated.result["tokens"] == 5
    assert updated.result["tool_calls"] == 0


@pytest.mark.parametrize("agent_type", ["code", "sql"])
def test_existing_factory_tools_preserved(offline, monkeypatch, redis_client, agent_type):
    from harness.tools.code_tools import ApplyPatchTool, LintCodeTool, RunCodeTool
    from harness.tools.file_tools import ListWorkspaceTool, ReadFileTool, WriteFileTool

    monkeypatch.setattr("harness.llm.factory.build_router", lambda cfg: None)
    agent = _build_agent(agent_type, offline, redis_client=redis_client)
    assert agent.agent_type == agent_type
    assert {tool.name for tool in agent._tool_registry.list_tools()} == {
        tool.name for tool in (ReadFileTool(), WriteFileTool(), ListWorkspaceTool(),
                              RunCodeTool(), LintCodeTool(), ApplyPatchTool())
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,expected", [
    ("research", "failed"), ("review", "partial_failed"),
    ("cancel-research", "interrupted"), ("cancel-review", "interrupted"),
    ("timeout-review", "interrupted"),
])
async def test_workflow_terminal_state_offline(offline, monkeypatch, redis_client, failure, expected, caplog):
    """State-machine regression only: FakeRedis, NOT an RQ/HTTP acceptance test."""
    import asyncio
    from dataclasses import asdict
    from datetime import UTC, datetime
    from harness.llm.router import LLMRouter
    from harness.core.errors import FailureClass, LLMError
    from harness.orchestrator.research_workflow import WorkflowRecord, workflow_key
    from harness.workers.research_workflow_job import _execute_workflow

    plan = build_research_review_plan()
    record = WorkflowRecord(workflow_id=plan.plan_id, tenant_id="offline-test", request_hash="unit",
                            rq_job_id="unit-job", queue="unit", created_at=datetime.now(UTC),
                            updated_at=datetime.now(UTC), plan_id=plan.plan_id, plan=asdict(plan),
                            subtasks={name: {"status": "pending", "run_id": None}
                                      for name in ("research", "review")})
    key = workflow_key(record.tenant_id, record.workflow_id)
    await redis_client.set(key, record.model_dump_json())
    calls = []

    async def complete(messages, **kwargs):
        name = "research" if "You are the Research Agent." in kwargs["system"] else "review"
        calls.append(name)
        if failure == "cancel-" + name:
            raise asyncio.CancelledError()
        if failure == "timeout-" + name:
            raise LLMError("synthetic-provider-secret-marker", failure_class=FailureClass.LLM_TIMEOUT)
        if failure == name:
            raise RuntimeError("synthetic-provider-secret-marker")
        return LLMResponse(content="SIMULATED trusted research", input_tokens=5, output_tokens=4)

    async def healthy():
        return True

    def router(cfg):
        instance = LLMRouter()
        instance.register(SimpleNamespace(provider_name="mock", model="mock", complete=complete,
                                           health_check=healthy))
        return instance

    monkeypatch.setattr("harness.llm.factory.build_router", router)
    monkeypatch.setattr("harness.workers.research_workflow_job.Settings", lambda **kw: offline)
    # The existing fixture disables TraceRecorder; provide its async close only.
    monkeypatch.setattr("harness.workers.research_workflow_job._close_agent", AsyncMock())
    with pytest.raises(RuntimeError):
        await _execute_workflow(record.workflow_id, record.tenant_id, record.rq_job_id)
    final = WorkflowRecord.model_validate_json(await redis_client.get(key))
    assert final.status == expected
    if failure.endswith("review"):
        assert final.result["research"] == "SIMULATED trusted research"
    for child in final.subtasks.values():
        if child.get("run_id"):
            run = json.loads(await redis_client.get("harness:run:" + child["run_id"]))
            assert run["status"] == child["status"]
            assert "synthetic-provider-secret-marker" not in json.dumps(run)
    assert "synthetic-provider-secret-marker" not in caplog.text
    before = list(calls)
    assert (await _execute_workflow(record.workflow_id, record.tenant_id, record.rq_job_id))["executed"] is False
    assert calls == before
