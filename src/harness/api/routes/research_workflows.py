"""Independent research workflow submission/query API (B3.1 only)."""

import asyncio
from collections.abc import Generator
from typing import Annotated, Any, Literal

import redis as sync_redis
from fastapi import APIRouter, Depends, Header, HTTPException, Response, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from rq import Queue

from harness.api.deps import get_current_tenant, get_redis, get_optional_release_principal
from harness.core.config import get_config
from harness.orchestrator.research_workflow import (
    IdempotencyConflict,
    WorkflowRecord,
    submit_workflow,
    workflow_key,
)

router = APIRouter()
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
IdempotencyKey = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._-]{1,128}$")]


class WorkflowRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    mode: Literal["simulated", "pubmed"] = "simulated"
    max_results: int = Field(default=10, ge=1, le=20, strict=True)
    include_analysis: bool = Field(default=False, strict=True)
    target_papers: int | None = Field(default=None, ge=1, le=20, strict=True)
    require_target: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def validate_analysis_mode(self):
        if self.include_analysis and self.mode != "pubmed":
            raise ValueError("Analysis requires pubmed mode")
        if self.require_target and self.target_papers is None:
            raise ValueError("require_target needs target_papers")
        if self.target_papers is not None and (self.mode != "pubmed" or self.target_papers > self.max_results):
            raise ValueError("Target requires PubMed and cannot exceed max_results")
        return self


class WorkflowResponse(WorkflowRecord):
    status_url: str
    publication_notice: str = "Computed result only; formal publication requires a current B9 release permission."


def get_submission_queue() -> Generator[Queue, None, None]:
    """Same configured Redis database as the API; sync RQ runs off the event loop."""
    conn = sync_redis.Redis.from_url(
        get_config().redis_url, decode_responses=False,
        socket_connect_timeout=5, socket_timeout=5,
    )
    try:
        yield Queue("agent", connection=conn)
    finally:
        conn.close()


def _response(record: WorkflowRecord) -> WorkflowResponse:
    from harness.orchestrator.paper_progress import update_paper_progress
    update_paper_progress(record)
    data = record.model_dump()
    # Internal attempt bodies remain in the trusted audit store, not the public
    # progress response. Preserve counters and correlation IDs without copying
    # raw model text or unvalidated fields into this API.
    attempt_fields = {"index", "pmids", "status", "output_limit", "model_operation_id",
                      "input_tokens", "output_tokens", "error", "response_hash", "result_hash"}
    for progress in data.get("evidence_progress", {}).values():
        if isinstance(progress, dict) and "batch_attempts" in progress:
            progress["batch_attempts"] = [
                {k: v for k, v in attempt.items() if k in attempt_fields}
                for attempt in progress["batch_attempts"] if isinstance(attempt, dict)]
    return WorkflowResponse(**data,
                            status_url=f"/research-workflows/{record.workflow_id}")


@router.post("", status_code=202, response_model=WorkflowResponse)
async def create_workflow(
    body: WorkflowRequest,
    response: Response,
    idempotency: Annotated[IdempotencyKey, Header(alias="Idempotency-Key")],
    tenant_id: str = Depends(get_current_tenant),
    queue: Queue = Depends(get_submission_queue),
    principal: dict | None = Depends(get_optional_release_principal),
) -> WorkflowResponse:
    if principal is not None and principal["tenant_id"] != tenant_id:
        raise HTTPException(403, "Identity tenant mismatch")
    try:
        record = await asyncio.to_thread(
            submit_workflow, queue, tenant_id, idempotency, body.question, body.mode, body.max_results, body.include_analysis,
            principal["sub"] if principal else None,
            target_papers=body.target_papers, require_target=body.require_target,
        )
    except IdempotencyConflict:
        raise HTTPException(409, "Idempotency-Key already used for a different request") from None
    except Exception:
        # A lost EXEC response is ambiguous: never delete/re-enqueue here.
        raise HTTPException(503, "Submission unavailable; retry with the same Idempotency-Key") from None
    result = _response(record)
    response.headers["Location"] = result.status_url
    return result


@router.get("/{workflow_id}", response_model=WorkflowResponse)
async def get_workflow(
    workflow_id: str,
    tenant_id: str = Depends(get_current_tenant),
    redis: Any = Depends(get_redis),
) -> WorkflowResponse:
    try:
        raw = await redis.get(workflow_key(tenant_id, workflow_id))
        record = WorkflowRecord.model_validate_json(raw) if raw is not None else None
    except Exception:
        raise HTTPException(503, "Workflow storage unavailable") from None
    if record is None or record.tenant_id != tenant_id or record.workflow_id != workflow_id:
        raise HTTPException(404, "Workflow not found")
    return _response(record)


@router.get("/{workflow_id}/observability")
async def workflow_observability(workflow_id: str, request: Request,
    tenant_id: str = Depends(get_current_tenant), redis: Any = Depends(get_redis),
    principal: dict | None = Depends(get_optional_release_principal)):
    from harness.orchestrator.medical_observability import observe
    from harness.orchestrator.medical_approval import ReleaseError
    if principal and principal['tenant_id'] != tenant_id:
        raise HTTPException(403, 'Identity tenant mismatch')
    try:
        return await observe(redis, getattr(request.app.state, 'trace_recorder', None), tenant_id, workflow_id, principal)
    except ReleaseError:
        raise HTTPException(404, 'WORKFLOW_NOT_FOUND') from None
    except Exception:
        raise HTTPException(503, 'OBSERVATION_UNAVAILABLE') from None
