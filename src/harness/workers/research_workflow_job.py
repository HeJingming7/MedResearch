"""One RQ job executes the native research/review DAG; no automatic recovery."""

import asyncio
import copy
import json
import uuid
from contextlib import AsyncExitStack
from datetime import UTC, datetime

import redis.asyncio as aioredis
from rq import get_current_job

from harness.core.config import Settings
from harness.core.errors import FailureClass, LLMError
from harness.orchestrator.planner import SubTask, TaskPlan
from harness.orchestrator.research_workflow import claim_workflow, save_owned_workflow
from harness.orchestrator.runner import AgentRunner
from harness.orchestrator.scheduler import Scheduler
from harness.workers.agent_worker import _build_agent


class HandoffError(Exception):
    pass


class _WorkflowRunner:
    """Persist child identities/results, delegating execution to AgentRunner."""

    def __init__(self, runner, redis, workflow, recovery=None, reusable=None):
        self.runner, self.redis, self.workflow = runner, redis, workflow
        self.recovery, self.reusable = recovery, reusable or {}
        self.handoff_error = False
        self.interrupted = False
        self.uncertain_agents = set()

    async def create_run(self, *, tenant_id, agent_type, task, metadata):
        if agent_type in self.reusable:
            return self.reusable[agent_type]
        if agent_type == "analysis":
            if self.workflow.evidence_progress.get("review", {}).get("decision") != "approved":
                raise HandoffError("Analysis requires approved Review")
            for name in ("research", "review"):
                source = await self.runner.get_run(getattr(self.workflow, name + "_run_id"))
                if not source or source.status != "completed" or source.tenant_id != tenant_id:
                    raise HandoffError("Analysis requires completed trusted predecessors")
                metadata[name + "_output"] = (source.result or {}).get("output", "")
            metadata.update(evidence_reference=self.workflow.evidence_reference,
                            review_progress=copy.deepcopy(self.workflow.evidence_progress.get("review", {})),
                            research_progress=copy.deepcopy(self.workflow.evidence_progress.get("research", {})))
            task = "Synthesize the full verified evidence and predecessor outputs from trusted metadata."
        if agent_type == "review":
            source = await self.runner.get_run(self.workflow.research_run_id)
            output = (source.result or {}).get("output", "") if source else ""
            if self.workflow.mode == "pubmed":
                if not source or source.status != "completed" or not self.workflow.evidence_reference:
                    raise HandoffError("Missing PubMed research evidence")
                metadata.update(evidence_reference=self.workflow.evidence_reference, research_output=output,
                                research_progress=copy.deepcopy(self.workflow.evidence_progress.get("research", {})))
                # Full research output lives in trusted metadata, not the truncated text.
                task = "Review the complete PubMed evidence and research output in trusted metadata."
            elif (not source or source.status != "completed" or not output or len(output) > 2000
                    or metadata.get("predecessor_research_output") != output
                    or not task.endswith("[Output from research]: " + output)):
                self.handoff_error = True
                raise HandoffError("Incomplete research handoff")
        record = await self.runner.create_run(tenant_id=tenant_id, agent_type=agent_type,
                                               task=task, metadata=metadata)
        setattr(self.workflow, f"{agent_type}_run_id", record.run_id)
        self.workflow.subtasks[agent_type] = {"run_id": record.run_id, "status": "pending"}
        await save_owned_workflow(self.redis, self.workflow)
        return record

    async def execute_run(self, run_id):
        for record in self.reusable.values():
            if record.run_id == run_id:
                from harness.orchestrator.medical_observability import record_reuse
                await record_reuse(self.redis, self.workflow, record)
                return record
        record = await self.runner.get_run(run_id)
        child = self.workflow.subtasks[record.agent_type]
        child["status"] = "running"
        await save_owned_workflow(self.redis, self.workflow)
        try:
            record = await self.runner.execute_run(run_id)
        except (Exception, asyncio.CancelledError):
            # Cancellation escapes native Runner's Exception handler. Re-read
            # persisted truth before closing a still-pending/running child.
            self.interrupted = True
            record = await self.runner.get_run(run_id)
            if record is not None and record.status in {"pending", "running"}:
                await save_owned_workflow(self.redis, self.workflow)  # verify ownership first
                record.status = "interrupted"
                record.completed_at = datetime.now(UTC)
                record.result = {"run_id": run_id, "success": False,
                                 "error_message": "Execution interrupted; inference outcome unknown"}
                await self.runner.update_run(record)
            if record is not None:
                self._copy_child(child, record)
                await save_owned_workflow(self.redis, self.workflow)
            raise
        if record.status == "failed" and (record.agent_type in self.uncertain_agents or
                (record.result or {}).get("failure_class") == FailureClass.LLM_TIMEOUT.value):
            # A provider timeout does not prove that the external inference did not run.
            self.interrupted = True
            await save_owned_workflow(self.redis, self.workflow)
            record.status = "interrupted"
            await self.runner.update_run(record)
        self._copy_child(child, record)
        if self.recovery is not None:
            await self.recovery.save_node(record)
        await save_owned_workflow(self.redis, self.workflow)
        return record

    @staticmethod
    def _copy_child(child, record):
        child.update(status=record.status,
                     started_at=record.started_at.isoformat() if record.started_at else None,
                     completed_at=record.completed_at.isoformat() if record.completed_at else None,
                     result={k: v for k, v in (record.result or {}).items() if k != "error_message"},
                     error=None if record.status == "completed" else {"code": "AGENT_FAILED"})


async def _close_agent(agent):
    async with AsyncExitStack() as closing:
        closing.push_async_callback(agent._trace_recorder.close)
        for entry in agent._llm_router._config.providers:
            client = getattr(entry.provider, "_client", None)
            if client is not None:
                closing.push_async_callback(client.close)


async def _execute_workflow(workflow_id: str, tenant_id: str, rq_job_id: str, *, resume=False):
    cfg = Settings(_env_file=None)
    async with AsyncExitStack() as closing:
        redis = aioredis.from_url(cfg.redis_url, decode_responses=True,
                                 socket_connect_timeout=5, socket_timeout=5)
        closing.push_async_callback(redis.aclose)
        from harness.orchestrator.medical_recovery import ACTIVE_RECOVERY, MedicalRecovery, RecoveryError, acquire, enabled
        from harness.orchestrator.research_workflow import WorkflowRecord, workflow_key
        raw = await redis.get(workflow_key(tenant_id, workflow_id))
        initial = WorkflowRecord.model_validate_json(raw) if raw else None
        from harness.orchestrator.medical_call_controls import (
            ACTIVE_CONTROLS, MedicalCallControls, ControlDenied, ControlUncertain, configuration as control_configuration)
        current_controls = control_configuration()
        if initial is not None and initial.call_controls != current_controls:
            raise ControlDenied("API_WORKER_CONTROL_CONFIG_MISMATCH")
        recovery, reusable = None, {}
        if initial is not None and initial.recovery_version not in (None, 1):
            raise RecoveryError("BLOCKED")
        if initial is not None and initial.recovery_version == 1:
            if not enabled() or initial.rq_job_id != rq_job_id or initial.tenant_id != tenant_id:
                raise RecoveryError("BLOCKED")
            if not resume and initial.status != "queued":
                return {"workflow_id": workflow_id, "executed": False}
            if resume and initial.status == "completed":
                verified = await MedicalRecovery(redis, initial).reusable(
                    AgentRunner(redis, None, workspace_base=cfg.workspace_base_path))
                if len(verified) != len(initial.subtasks):
                    raise RecoveryError("BLOCKED")
                return {"workflow_id": workflow_id, "status": "COMPLETED", "executed": False}
            workflow = await acquire(redis, initial, uuid.uuid4().hex, resume=resume)
            recovery = MedicalRecovery(redis, workflow)
            token = ACTIVE_RECOVERY.set(recovery)
            closing.callback(ACTIVE_RECOVERY.reset, token)
            if resume:
                # Validate BEFORE connecting MCP, initializing vectors or creating agents.
                try:
                    reusable = await recovery.reusable(AgentRunner(redis, None, workspace_base=cfg.workspace_base_path))
                    for name, record in reusable.items():
                        setattr(workflow, name + "_run_id", record.run_id)
                        _WorkflowRunner._copy_child(workflow.subtasks[name], record)
                    workflow.error = None
                    workflow.completed_at = None
                    await save_owned_workflow(redis, workflow)
                except Exception as exc:
                    code = exc.code if isinstance(exc, RecoveryError) else "BLOCKED"
                    await recovery.mutate(lambda data: data.update(recovery_status=code))
                    raise RecoveryError(code) from None
        else:
            if resume:
                raise RecoveryError("BLOCKED")
            workflow = await claim_workflow(redis, tenant_id, workflow_id, uuid.uuid4().hex, rq_job_id)
        if workflow is None:
            return {"workflow_id": workflow_id, "executed": False}
        adapter = None
        mcp = None
        try:
            controls = None
            if workflow.call_controls:
                controls = MedicalCallControls(redis, tenant_id, workflow_id, workflow.call_controls, redis_url=cfg.redis_url)
                await redis.ping()
                control_token = ACTIVE_CONTROLS.set(controls)
                closing.callback(ACTIVE_CONTROLS.reset, control_token)
            if workflow.rq_job_id != rq_job_id:
                raise ValueError("Job identity mismatch")
            plan_snapshot = copy.deepcopy(workflow.plan) if recovery is not None else workflow.plan
            plan = TaskPlan(**{**plan_snapshot, "subtasks": [SubTask(**st) for st in plan_snapshot["subtasks"]]})
            expected = [("research", "research", []), ("review", "review", ["research"])]
            if workflow.include_analysis:
                if workflow.mode != "pubmed":
                    raise ValueError("Analysis requires PubMed")
                expected.append(("analysis", "analysis", ["review"]))
            if (plan.plan_id != workflow_id or plan.validate()
                    or [(s.id, s.agent_type, s.depends_on) for s in plan.subtasks]
                    != expected):
                raise ValueError("Invalid research workflow plan")
            large_evidence = workflow.mode == "pubmed" and (plan.subtasks[0].metadata.get("max_results", 10) > 10
                or plan.subtasks[0].metadata.get("batch_isolation_version") == 1)
            for st in plan.subtasks:
                st.metadata.update(workflow_id=workflow_id, execution_owner=workflow.execution_owner,
                                   recovery_epoch=workflow.recovery_epoch, max_steps=1, max_tokens=4000,
                                   timeout_seconds=90, stream_tokens=False)
                if workflow.mode == "pubmed":
                    st.metadata.update(workflow_mode="pubmed", max_tokens=24000)
                    if large_evidence:
                        st.metadata.update(max_tokens=1500000, timeout_seconds=1200)
            from harness.agents.research_tool_calling import enabled, install
            tool_mode = workflow.mode == "pubmed" and enabled()
            from harness.tools.medical_mcp import enabled as mcp_enabled, MedicalMCPConnection
            mcp_mode = workflow.mode == "pubmed" and mcp_enabled()
            if mcp_mode and not tool_mode:
                raise ValueError("Medical MCP requires Research Tool Calling")
            if tool_mode:
                plan.subtasks[0].metadata["max_steps"] = 2

            async def publish(ref):
                workflow.evidence_reference = ref
                await save_owned_workflow(redis, workflow)

            async def persist(name, progress):
                workflow.evidence_progress[name] = copy.deepcopy(progress)
                await save_owned_workflow(redis, workflow)

            if mcp_mode and "research" not in reusable:
                mcp = MedicalMCPConnection(persist)
                # Same task connects and disconnects; Scheduler children only call tools.
                await mcp.connect()
                closing.push_async_callback(mcp.close)

            attempts = {s.id: 0 for s in plan.subtasks}
            research_generations_sent = set()
            medical = None
            if workflow.medical_enhancements and "research" not in reusable:
                from harness.orchestrator.evidence import EvidenceStore
                from harness.orchestrator.medical_workflow_context import WorkflowMedicalContext
                medical = WorkflowMedicalContext(workflow, redis, EvidenceStore(redis), persist)
                closing.push_async_callback(medical.close)
                await medical.initialize()

            from harness.agents.medical_structured_output import review_configuration, analysis_configuration
            review_structured = review_configuration()
            analysis_structured = analysis_configuration()
            governance = None
            agent_governance = {}
            for kind, config in (("review", review_structured), ("analysis", analysis_structured)):
                if config and config.get("budget"):
                    if recovery is None or controls is None or not config["enabled"]:
                        raise ControlDenied("REGEN_REQUIRES_RECOVERY_AND_CONTROLS")
                    from harness.orchestrator.review_regeneration import ReviewRegenerationGovernance
                    if governance is not None and governance.policy != config["budget"]:
                        raise ControlDenied("REGEN_SHARED_BUDGET_MISMATCH")
                    agent_governance[kind] = ReviewRegenerationGovernance(recovery, config["budget"], agent_type=kind)
                    governance = governance or agent_governance[kind]
                    recovery.model_governance = governance

            def factory(agent_type):
                agent = _build_agent(agent_type, cfg, redis_client=redis)
                closing.push_async_callback(_close_agent, agent)
                logical_generation = [0]
                pending_generation = []
                if recovery is not None or controls is not None:
                    # One operation per logical Router call. Router fallbacks encounter
                    # the SAME reservation and cannot issue another provider request.
                    original_router_complete = agent._llm_router.complete
                    async def guarded_router(*args, **kwargs):
                        if recovery is not None:
                            await recovery.bind_route(agent._llm_router._config.providers)
                        if governance is not None:
                            logical_generation[0] = (pending_generation.pop() if pending_generation
                                                     else await governance.allocate(agent_type))
                        else:
                            logical_generation[0] += 1
                        from harness.orchestrator.medical_recovery import digest
                        agent._last_model_operation_id = digest([workflow_id, agent_type, "model", logical_generation[0]])
                        if agent_type == "analysis" and analysis_structured and analysis_structured["enabled"] and recovery is not None:
                            scope = dict(agent._analysis_stage)
                            scope.update(operation_id=agent._last_model_operation_id)
                            def record_stage(data):
                                scope["config_fingerprint"] = data["config_fingerprint"]
                                data.setdefault("analysis_stages", {})[agent._last_model_operation_id] = scope
                            await recovery.mutate(record_stage)
                        return await original_router_complete(*args, **kwargs)
                    agent._llm_router.complete = guarded_router
                    agent._llm_router._cache = None
                if controls is not None:
                    from harness.llm.openai_provider import OpenAIProvider
                    providers = [e.provider for e in agent._llm_router._config.providers if e.enabled]
                    if len(providers) != 1 or not (isinstance(providers[0], OpenAIProvider) or providers[0].provider_name == "mock"):
                        raise ControlDenied("CONTROL_REQUIRES_SINGLE_PROVIDER")
                    for provider in providers:
                        if isinstance(provider, OpenAIProvider):
                            provider._max_retries = 0
                            if provider._client is not None:
                                provider._client.max_retries = 0
                        # Native health_check lists remote models BEFORE admission.
                        # Controlled mode uses actual admitted calls as probes instead.
                        async def local_health_check():
                            return True
                        provider.health_check = local_health_check
                    agent._medical_controls = controls
                    agent._medical_cache_allowed = agent_type == "research" and not tool_mode and recovery is None
                    from harness.orchestrator.medical_recovery import digest
                    agent._medical_cache_route = [{"provider": p.provider_name, "model": p.model,
                        "endpoint_hash": digest(getattr(p, "_base_url", None))} for p in providers]
                if agent._tool_registry.list_tools():
                    raise ValueError("Research workflow must be tool-free")
                if workflow.mode == "pubmed":
                    from harness.orchestrator.evidence import EvidenceStore
                    from harness.tools.pubmed_evidence import PubMedEvidenceTool
                    store = EvidenceStore(redis)
                    agent._pubmed_binding = dict(store=store, tenant_id=tenant_id, workflow_id=workflow_id,
                        publish=publish, persist=persist, reference=lambda: workflow.evidence_reference,
                        large_evidence=large_evidence, batch_isolation=plan.subtasks[0].metadata.get("batch_isolation_version") == 1,
                        target_papers=workflow.target_papers,
                        require_target=workflow.require_target, research_question=plan.original_task)
                    structured_config = {"review": review_structured, "analysis": analysis_structured}.get(agent_type)
                    if structured_config is not None:
                        agent._pubmed_binding[agent_type + "_structured"] = dict(structured_config)
                        if agent_type == "analysis" and recovery is not None:
                            async def analysis_attempt_audit(operation):
                                cp = await recovery.read()
                                if cp.get("model_budget", {}).get("blocked"):
                                    raise ControlDenied("REGEN_USAGE_EXCEEDS_RESERVATION")
                                op = cp["operations"].get(operation, {})
                                if op.get("state") != "completed" or op.get("agent") != "analysis":
                                    raise ControlDenied("REGEN_PARENT_NOT_COMPLETED")
                                return dict(generation=op["generation"], request_hash=op["request_hash"],
                                            config_fingerprint=cp["config_fingerprint"])
                            agent._pubmed_binding["analysis_attempt_audit"] = analysis_attempt_audit
                        own_governance = agent_governance.get(agent_type)
                        if own_governance is not None:
                            async def regenerate(*, intent, messages, system, max_tokens):
                                from harness.agents.medical_structured_output import RegenerationRequest
                                if not isinstance(intent, RegenerationRequest) or intent.agent_type != agent_type:
                                    raise ControlDenied("INVALID_REGEN_INTENT")
                                parent, batch, evidence_hash = intent.parent_operation_id, intent.batch_id, intent.evidence_hash
                                current = await store.load_bundle(tenant_id=tenant_id, workflow_id=workflow_id,
                                                                  reference=workflow.evidence_reference)
                                if current.content_hash != evidence_hash:
                                    raise ControlDenied("REGEN_EVIDENCE_CHANGED")
                                from hashlib import sha256
                                parent_record = (await recovery.read())["operations"].get(parent, {})
                                original_content = parent_record.get("result", {}).get("content")
                                if (not isinstance(original_content, str) or
                                        sha256(original_content.encode("utf-8")).hexdigest() != intent.response_hash):
                                    raise ControlDenied("REGEN_PARENT_RESPONSE_MISMATCH")
                                providers = [e.provider for e in agent._llm_router._config.providers if e.enabled]
                                if len(providers) != 1:
                                    raise ControlDenied("REGEN_REQUIRES_SINGLE_PROVIDER")
                                p = providers[0]
                                request = dict(args=[messages], kwargs=dict(system=system, tools=None, max_tokens=max_tokens),
                                               provider=p.provider_name, model=p.model)
                                scope = {}
                                if agent_type == "analysis":
                                    from harness.agents.medical_structured_output import MedicalStructuredOutputHandler, analysis_regeneration_allowed
                                    from harness.agents.analysis_agent import ResearchReport
                                    outcome = MedicalStructuredOutputHandler(enabled=True).process(
                                        original_content, ResearchReport, attempt_id=parent)
                                    if not analysis_regeneration_allowed(outcome):
                                        raise ControlDenied("STRUCTURED_REGEN_NOT_ADMITTED")
                                    checkpoint = await recovery.read()
                                    stage = checkpoint.get("analysis_stages", {}).get(parent, {})
                                    if (stage.get("stage_id") != intent.stage_id or stage.get("batch_id") != batch
                                            or stage.get("evidence_hash") != evidence_hash
                                            or stage.get("evidence_bundle_id") != current.evidence_bundle_id):
                                        raise ControlDenied("REGEN_STAGE_MISMATCH")
                                    scope = dict(stage_id=intent.stage_id, evidence_bundle_id=current.evidence_bundle_id)
                                grant = await own_governance.claim(parent, batch, request, evidence_hash, **scope)
                                from harness.agents.medical_structured_output import RegenerationIntent
                                intent = RegenerationIntent(grant["operation_id"], parent, grant["generation"])
                                pending_generation.append(intent.generation)
                                try:
                                    response = await agent._llm_router.complete(messages=messages, system=system,
                                        max_tokens=max_tokens, tools=None, tenant_id=tenant_id, skip_cache=True)
                                    return response, grant
                                except BaseException as exc:
                                    await own_governance.failed(exc)
                                    raise
                            agent._pubmed_binding[agent_type + "_regenerate"] = regenerate
                            agent._pubmed_binding[agent_type + "_regeneration_finish"] = own_governance.finish
                    if agent_type == "research":
                        if medical is not None:
                            agent._pubmed_binding["medical_context"] = medical
                        from harness.safety.pipeline_factory import build_pipeline, get_default_config
                        safety_config = get_default_config("research")
                        safety_config.allowed_tools = ["pubmed_evidence"]
                        agent._safety_pipeline = build_pipeline("research", safety_config)
                        agent._tool_registry._safety_pipeline = agent._safety_pipeline
                        if tool_mode:
                            install(agent, agent._pubmed_binding,
                                    max_results=plan.subtasks[0].metadata.get("max_results", 10),
                                    search_tool=mcp)
                        else:
                            agent._tool_registry.register(PubMedEvidenceTool(store, tenant_id=tenant_id, workflow_id=workflow_id))
                # Sanitize at the provider boundary, BEFORE native Router/BaseAgent
                # log exceptions. Preserve native retry classification, not raw text.
                for entry in agent._llm_router._config.providers:
                    original = entry.provider.complete
                    if recovery is not None:
                        from harness.llm.openai_provider import OpenAIProvider
                        if not isinstance(entry.provider, OpenAIProvider) and entry.provider.provider_name != "mock":
                            raise RecoveryError("BLOCKED")
                        if isinstance(entry.provider, OpenAIProvider):
                            entry.provider._max_retries = 0
                            if entry.provider._client is not None:
                                entry.provider._client.max_retries = 0

                    async def safe_complete(*args, _original=original, _provider=entry.provider, **kwargs):
                        if workflow.mode == "pubmed":
                            if tool_mode and agent_type == "research":
                                # Reserve once per generation before the provider call. Router
                                # retry/fallback may reach this gate, but cannot resend it.
                                generation = agent._research_tool_stats["generations"]
                                if generation not in range(1, 22 if large_evidence else 3) or generation in research_generations_sent:
                                    raise LLMError("Research generation already attempted")
                                from harness.llm.openai_provider import OpenAIProvider
                                if isinstance(_provider, OpenAIProvider) and (
                                    _provider._max_retries != 0 or
                                    _provider._client is not None and _provider._client.max_retries != 0):
                                    raise LLMError("Research tool mode requires SDK retries disabled")
                                research_generations_sent.add(generation)
                            limit = (21 if agent_type in {"research", "analysis"} else 20) if large_evidence else (2 if tool_mode and agent_type == "research" else (1 if agent_type == "analysis" else 10))
                            if agent_type == "analysis" and "analysis" in agent_governance:
                                limit += 1
                            if attempts[agent_type] >= limit:
                                raise LLMError("PubMed model request limit reached")
                            attempts[agent_type] += 1
                            workflow.evidence_progress["provider_attempts"] = dict(attempts)
                            await save_owned_workflow(redis, workflow)
                        try:
                            if controls is not None:
                                from harness.llm.openai_provider import OpenAIProvider
                                if isinstance(_provider, OpenAIProvider) and (_provider._max_retries != 0 or
                                        _provider._client is not None and _provider._client.max_retries != 0):
                                    raise ControlDenied("SDK_RETRIES_FORBIDDEN")
                                request = {"args": args, "kwargs": kwargs, "provider": _provider.provider_name, "model": _provider.model}
                                if recovery is not None:
                                    await recovery.check_operation(agent_type, "model", logical_generation[0])
                                if plan.subtasks[0].metadata.get("batch_isolation_version") == 1:
                                    await controls.wait_for_capacity("model:" + _provider.provider_name + ":" + _provider.model,
                                                                     kwargs.get("max_tokens", 0))
                                reserve = (lambda send: recovery.call(agent_type, "model", logical_generation[0], request, send)) if recovery is not None else None
                                return await controls.execute("model:" + _provider.provider_name + ":" + _provider.model,
                                    f"{agent_type}:model:{logical_generation[0]}", lambda: _original(*args, **kwargs),
                                    tokens=kwargs.get("max_tokens", 0), reserve=reserve)
                            if recovery is not None:
                                return await recovery.call(agent_type, "model", logical_generation[0],
                                    {"args": args, "kwargs": kwargs, "provider": _provider.provider_name,
                                     "model": _provider.model}, lambda: _original(*args, **kwargs))
                            return await _original(*args, **kwargs)
                        except ControlDenied:
                            raise
                        except Exception as exc:
                            if getattr(exc, "not_sent", False):
                                # Budget/admission denial is known not sent, not an
                                # unknown external outcome. It still stops the node.
                                raise ControlDenied("MODEL_NOT_SENT") from None
                            if controls is not None:
                                adapter.uncertain_agents.add(agent_type)
                                raise ControlUncertain("MODEL_ATTEMPT_FAILED_NO_RETRY") from None
                            if getattr(exc, "failure_class", None) == FailureClass.LLM_TIMEOUT:
                                # Router may relabel exhausted providers as generic LLM_ERROR.
                                adapter.uncertain_agents.add(agent_type)
                            raise LLMError("Model request failed; provider details withheld",
                                           failure_class=getattr(exc, "failure_class", FailureClass.LLM_ERROR)) from None

                    entry.provider.complete = safe_complete
                return agent

            runner = AgentRunner(redis, factory, workspace_base=cfg.workspace_base_path)
            adapter = _WorkflowRunner(runner, redis, workflow, recovery, reusable)
            results = await Scheduler(adapter, max_concurrent=1, max_retries=0).execute_plan(
                plan, tenant_id, timeout=3600 if large_evidence else (270 if workflow.include_analysis else 180))
            for name in results:
                if workflow.subtasks[name].get("run_id") is None:
                    workflow.subtasks[name].update(status="skipped", error={"code": "NOT_EXECUTED"})
            if adapter.handoff_error:
                raise HandoffError("Incomplete research handoff")
            if adapter.interrupted:
                raise RuntimeError("Child inference outcome is uncertain")
            if not all(result.success for result in results.values()):
                raise RuntimeError("A child agent failed")
            if workflow.mode == "pubmed" and not all(
                    workflow.evidence_progress.get(name, {}).get("complete") for name in results):
                raise RuntimeError("Incomplete PubMed evidence coverage")
            if medical is not None:
                await medical.finish()
            if mcp is not None:
                await mcp.close()  # persist lifecycle while ownership is still running
            workflow.status = "completed"
            workflow.result = {name: result.output for name, result in results.items()}
            if workflow.include_analysis:
                report = json.loads(results["analysis"].output)
                workflow.result["report"] = report
                workflow.result["report_text"] = "PubMed metadata and abstracts only; not full-text verification.\n" + json.dumps(report, ensure_ascii=False, indent=2)
            from harness.orchestrator.paper_progress import update_paper_progress, coverage_metadata
            update_paper_progress(workflow)
            if workflow.require_target and workflow.target_met is not True:
                workflow.status = "partial_failed"
                workflow.error = {"code": "TARGET_SHORTFALL", "message": "Required paper target was not met"}
                update_paper_progress(workflow)
            if workflow.target_papers is not None:
                workflow.result["paper_coverage"] = coverage_metadata(workflow)
        except (Exception, asyncio.CancelledError) as exc:
            if mcp is not None:
                try:
                    await mcp.close()
                except Exception:
                    # Cleanup audit remains in research_mcp; do not leave the
                    # business record running just because shutdown failed.
                    exc = RuntimeError("MCP_CLEANUP_FAILED")
            uncertain = isinstance(exc, (TimeoutError, asyncio.CancelledError)) or (
                adapter is not None and adapter.interrupted)
            successful = {name: child["result"]["output"] for name, child in workflow.subtasks.items()
                          if child.get("status") == "completed" and child.get("result", {}).get("success")}
            workflow.status = "interrupted" if uncertain else ("partial_failed" if successful else "failed")
            workflow.result = successful or None
            for child in workflow.subtasks.values():
                if child.get("run_id") is None:
                    child.update(status="skipped", error={"code": "NOT_EXECUTED"})
            code = "HANDOFF_INCOMPLETE" if isinstance(exc, HandoffError) else (
                "WORKFLOW_TIMEOUT" if isinstance(exc, (TimeoutError, asyncio.CancelledError)) else "WORKFLOW_FAILED")
            workflow.error = {"code": code, "message": "Workflow did not complete; inspect child Run IDs."}
        workflow.completed_at = datetime.now(UTC)
        workflow.elapsed_seconds = (workflow.completed_at - workflow.started_at).total_seconds()
        if recovery is not None:
            cp = await recovery.read()
            recovery_status = ("UNCERTAIN" if (any(op["state"] in {"reserved", "uncertain"}
                    for op in cp["operations"].values()) or
                    any(cp.get(k, {}).get("state") in {"RESERVED", "SENT", "UNCERTAIN"}
                        for k in ("review_regeneration", "analysis_regeneration"))) else
                "COMPLETED" if workflow.status == "completed" else "BLOCKED")
            if recovery_status == "UNCERTAIN":
                workflow.status = "interrupted"
                workflow.error = {"code": "UNCERTAIN", "message": "External call outcome requires manual inspection"}
            await recovery.mutate(lambda data: data.update(recovery_status=recovery_status))
        await save_owned_workflow(redis, workflow)
        if workflow.status != "completed":
            raise RuntimeError(workflow.error["code"])
        return {"workflow_id": workflow_id, "status": workflow.status,
                "research_run_id": workflow.research_run_id, "review_run_id": workflow.review_run_id}


def process_research_workflow_job(workflow_id: str):
    """RQ-importable sync entry; called by SimpleWorker outside any async loop."""
    job = get_current_job()
    if job is None:
        raise RuntimeError("Research workflow requires an RQ job context")
    if job.meta.get("workflow_id") != workflow_id or not job.meta.get("tenant_id"):
        raise RuntimeError("Invalid workflow job metadata")
    try:
        return asyncio.run(_execute_workflow(workflow_id, job.meta["tenant_id"], job.id))
    except Exception:
        raise RuntimeError("Research workflow job failed; inspect workflow status") from None


def process_research_recovery_job(workflow_id: str):
    """Trusted administrative NEW RQ job only. Never requeue the original job.

    Metadata must name tenant_id, workflow_id and original_job_id. Recovery also
    requires the recorded local executor PID to be absent. No HTTP auto-retry.
    """
    job = get_current_job()
    if (job is None or job.meta.get("workflow_id") != workflow_id or not job.meta.get("tenant_id")
            or not job.meta.get("original_job_id") or job.id == job.meta["original_job_id"]):
        raise RuntimeError("BLOCKED")
    return asyncio.run(_execute_workflow(workflow_id, job.meta["tenant_id"],
        job.meta["original_job_id"], resume=True))
