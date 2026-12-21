"""Research workflow submission and fenced state; no automatic recovery."""

import hashlib
import json
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field
from redis.exceptions import WatchError
from rq import Queue

from harness.agents.research_workflow import build_research_review_plan


class WorkflowRecord(BaseModel):
    workflow_id: str
    tenant_id: str
    submitted_by: str | None = None
    schema_version: int = 1
    mode: Literal["simulated", "pubmed"] = "simulated"
    include_analysis: bool = False
    target_papers: int | None = None
    require_target: bool = False
    target_met: bool | None = None
    paper_progress: dict[str, Any] = Field(default_factory=dict)
    paper_sets: dict[str, list[str]] = Field(default_factory=dict)
    shortfall_reasons: list[dict[str, Any]] = Field(default_factory=list)
    medical_enhancements: dict[str, Any] = Field(default_factory=dict)
    analysis_run_id: str | None = None
    evidence_reference: dict[str, Any] | None = None
    evidence_progress: dict[str, Any] = Field(default_factory=dict)
    request_hash: str
    rq_job_id: str
    queue: str
    status: Literal["queued", "running", "completed", "failed", "partial_failed", "interrupted"] = "queued"
    execution_enabled: bool = True
    execution_owner: str | None = None
    call_controls: dict[str, Any] | None = None
    recovery_version: int | None = None
    recovery_epoch: int = 0
    started_at: datetime | None = None
    completed_at: datetime | None = None
    elapsed_seconds: float | None = None
    research_run_id: str | None = None
    review_run_id: str | None = None
    created_at: datetime
    updated_at: datetime
    plan_id: str
    plan: dict[str, Any]
    subtasks: dict[str, dict[str, Any]] = Field(default_factory=dict)
    result: Any = None
    error: Any = None


class IdempotencyConflict(Exception):
    pass


class SubmissionUnavailable(Exception):
    pass


def tenant_scope(tenant_id: str) -> str:
    return hashlib.sha256(tenant_id.encode()).hexdigest()


def workflow_key(tenant_id: str, workflow_id: str) -> str:
    return f"harness:research_workflow:{tenant_scope(tenant_id)}:{workflow_id}"


def idempotency_key(tenant_id: str, key: str) -> str:
    digest = hashlib.sha256(key.encode()).hexdigest()
    return f"harness:research_workflow_idem:{tenant_scope(tenant_id)}:{digest}"


def submit_workflow(queue: Queue, tenant_id: str, key: str, question: str, mode: str = "simulated", max_results: int = 10, include_analysis: bool = False, submitted_by: str | None = None, *, target_papers: int | None = None, require_target: bool = False) -> WorkflowRecord:
    """Commit record, idempotency mapping and RQ enqueue in one Redis EXEC.

    The queue must share the API's Redis database. No unique=True: RQ's unique
    enqueue ignores external pipelines. No dependencies or automatic retries.
    Keys have no TTL in B3.1, so completed RQ-job expiry cannot expire idempotency.
    Redis transactions do not roll back runtime errors; validate/watch key types
    before MULTI. Infrastructure failures during EXEC still require reconciliation.
    """
    if not queue.is_async:
        raise SubmissionUnavailable("An asynchronous RQ queue is required")
    if mode not in {"simulated", "pubmed"}:
        raise ValueError("Invalid workflow mode")
    if type(max_results) is not int or not 1 <= max_results <= 20:
        raise ValueError("Invalid max_results")
    if type(include_analysis) is not bool or include_analysis and mode != "pubmed":
        raise ValueError("Analysis requires pubmed mode")
    if (type(require_target) is not bool or require_target and target_papers is None
            or target_papers is not None and (type(target_papers) is not int
                or not 1 <= target_papers <= max_results or mode != "pubmed")):
        raise ValueError("Invalid paper target")
    request = {"schema_version": 1, "question": question}
    if target_papers is not None:
        request.update(target_papers=target_papers, require_target=require_target, batch_isolation_version=1)
    from harness.orchestrator.medical_recovery import enabled as recovery_enabled
    recovery_mode = recovery_enabled()
    from harness.orchestrator.medical_call_controls import configuration as controls_configuration
    call_controls = controls_configuration()
    if call_controls:
        if mode != "pubmed":
            raise ValueError("Call controls require PubMed mode")
        request["call_controls"] = call_controls
    if recovery_mode:
        if mode != "pubmed":
            raise ValueError("Recovery requires PubMed evidence")
        request["recovery_version"] = 1
    if mode != "simulated":
        request["mode"] = mode  # preserve existing B3 idempotency hashes
        request["max_results"] = max_results
    if include_analysis:
        request["include_analysis"] = True
    from harness.orchestrator.medical_workflow_context import server_policy
    enhancements, _ = server_policy()
    if enhancements:
        if mode != "pubmed":
            raise ValueError("Medical enhancements require pubmed mode")
        request["medical_enhancements"] = enhancements
    request_hash = hashlib.sha256(json.dumps(
        request, sort_keys=True,
        ensure_ascii=False, separators=(",", ":"),
    ).encode()).hexdigest()
    idem = idempotency_key(tenant_id, key)
    for _ in range(5):
        with queue.connection.pipeline() as pipe:
            try:
                pipe.watch(idem)
                existing_id = pipe.get(idem)
                if existing_id:
                    if isinstance(existing_id, bytes):
                        existing_id = existing_id.decode()
                    raw = pipe.get(workflow_key(tenant_id, existing_id))
                    if raw is None:
                        raise SubmissionUnavailable("Idempotency record is incomplete")
                    record = WorkflowRecord.model_validate_json(raw)
                    if record.tenant_id != tenant_id or record.workflow_id != existing_id:
                        raise SubmissionUnavailable("Workflow identity mismatch")
                    if record.request_hash != request_hash:
                        raise IdempotencyConflict
                    return record

                workflow_id = uuid.uuid4().hex
                plan = build_research_review_plan(mode=mode, include_analysis=include_analysis)
                plan.plan_id = workflow_id
                plan.original_task = question
                for subtask in plan.subtasks:
                    subtask.task = f"User question: {question}\n\n{subtask.task}"
                    subtask.metadata["workflow_id"] = workflow_id
                    if mode == "pubmed":
                        subtask.metadata.update(workflow_mode=mode, query=question, max_results=max_results)
                        if target_papers is not None:
                            subtask.metadata.update(target_papers=target_papers, require_target=require_target, batch_isolation_version=1)
                now = datetime.now(UTC)
                record = WorkflowRecord(submitted_by=submitted_by, call_controls=call_controls,
                    recovery_version=1 if recovery_mode else None,
                    workflow_id=workflow_id, tenant_id=tenant_id, mode=mode, include_analysis=include_analysis,
                    medical_enhancements=enhancements,
                    target_papers=target_papers, require_target=require_target,
                    request_hash=request_hash, rq_job_id=f"research-workflow-{workflow_id}",
                    queue=queue.name, created_at=now, updated_at=now,
                    plan_id=workflow_id, plan=asdict(plan),
                    subtasks={st.id: {"status": "pending", "run_id": None}
                              for st in plan.subtasks},
                )
                job = queue.create_job(
                    "harness.workers.research_workflow_job.process_research_workflow_job",
                    args=(workflow_id,), job_id=record.rq_job_id,
                    timeout=3900 if max_results > 10 else (360 if include_analysis else 240),
                    meta={"workflow_id": workflow_id, "tenant_id": tenant_id},
                    description="Research to review workflow",
                )
                record_key = workflow_key(tenant_id, workflow_id)
                if recovery_mode:
                    from harness.orchestrator.medical_recovery import checkpoint_key, initial_checkpoint, seal
                    ck = checkpoint_key(tenant_id, workflow_id)
                    pipe.watch(ck)
                    if pipe.exists(ck):
                        raise SubmissionUnavailable("Recovery identity conflict")
                pipe.watch(record_key, job.key, queue.key, queue.redis_queues_keys)
                for redis_key, allowed in (
                    (record_key, {b"none"}), (job.key, {b"none"}),
                    (queue.key, {b"none", b"list"}),
                    (queue.redis_queues_keys, {b"none", b"set"}),
                ):
                    kind = pipe.type(redis_key)
                    if isinstance(kind, str):
                        kind = kind.encode()
                    if kind not in allowed:
                        raise SubmissionUnavailable("Redis key type or identity conflict")
                pipe.multi()
                pipe.set(record_key, record.model_dump_json())
                pipe.set(idem, workflow_id)
                if recovery_mode:
                    pipe.set(ck, seal(initial_checkpoint(record)))
                queue.enqueue_job(job, pipeline=pipe)
                pipe.execute()
                return record
            except WatchError:
                continue
    raise SubmissionUnavailable("Submission conflicted repeatedly; retry with the same key")


async def claim_workflow(redis, tenant_id: str, workflow_id: str, owner: str, rq_job_id: str | None = None):
    """Only queued can be claimed; no takeover or automatic retry."""
    key = workflow_key(tenant_id, workflow_id)
    for _ in range(5):
        async with redis.pipeline() as pipe:
            try:
                await pipe.watch(key)
                raw = await pipe.get(key)
                if raw is None:
                    raise SubmissionUnavailable("Workflow not found")
                record = WorkflowRecord.model_validate_json(raw)
                if record.tenant_id != tenant_id or record.workflow_id != workflow_id:
                    raise SubmissionUnavailable("Workflow identity mismatch")
                if rq_job_id is not None and record.rq_job_id != rq_job_id:
                    raise SubmissionUnavailable("Job identity mismatch")
                if record.status != "queued":
                    return None
                if not record.execution_enabled:
                    raise SubmissionUnavailable("Legacy workflow execution is disabled")
                record.status = "running"
                record.execution_owner = owner
                record.started_at = record.updated_at = datetime.now(UTC)
                pipe.multi()
                pipe.set(key, record.model_dump_json())
                await pipe.execute()
                return record
            except WatchError:
                continue
    raise SubmissionUnavailable("Execution claim conflicted")


async def save_owned_workflow(redis, record: WorkflowRecord) -> None:
    from harness.orchestrator.paper_progress import update_paper_progress
    update_paper_progress(record)
    """Fence every progress/terminal update against the current running owner."""
    key = workflow_key(record.tenant_id, record.workflow_id)
    for _ in range(5):
        async with redis.pipeline() as pipe:
            try:
                await pipe.watch(key)
                raw = await pipe.get(key)
                current = WorkflowRecord.model_validate_json(raw) if raw else None
                if (current is None or current.status != "running"
                        or current.execution_owner != record.execution_owner
                        or current.recovery_epoch != record.recovery_epoch):
                    raise SubmissionUnavailable("Workflow execution ownership lost")
                if record.recovery_version:
                    from harness.orchestrator.medical_recovery import checkpoint_key, decode
                    ck = checkpoint_key(record.tenant_id, record.workflow_id)
                    await pipe.watch(ck)
                    cp = decode(await pipe.get(ck), record.tenant_id, record.workflow_id)
                    if cp["recovery_owner"] != record.execution_owner or cp["recovery_epoch"] != record.recovery_epoch:
                        raise SubmissionUnavailable("Recovery execution ownership lost")
                record.updated_at = datetime.now(UTC)
                pipe.multi()
                pipe.set(key, record.model_dump_json())
                await pipe.execute()
                return
            except WatchError:
                continue
    raise SubmissionUnavailable("Workflow update conflicted")
