"""Version-bound medical release API; no Agent or RQ execution."""
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException, Header
from pydantic import BaseModel, ConfigDict
from fastapi.responses import Response
from harness.api.deps import get_release_principal, get_redis
from harness.orchestrator.medical_approval import MedicalApprovalManager, ReleaseError
from harness.orchestrator.medical_feedback import MedicalFeedbackChannel, FeedbackInput

router = APIRouter(prefix="/research-workflows", tags=["Medical release"])


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    format: Literal['json', 'markdown'] = 'json'


@router.post('/{workflow_id}/releases/{request_id}/artifacts', status_code=201)
async def export_report(workflow_id: str, request_id: str, body: ExportRequest,
    principal: dict = Depends(get_release_principal), redis=Depends(get_redis)):
    from harness.orchestrator.medical_report_export import MedicalReportExport
    try:
        return await MedicalReportExport(redis).create(principal, workflow_id, request_id, body.format)
    except ReleaseError as exc:
        raise HTTPException(403 if str(exc) in {'FORBIDDEN','APPROVER_REQUIRED'} else 409, str(exc)) from None


@router.get('/{workflow_id}/artifacts/{artifact_id}')
async def download_report(workflow_id: str, artifact_id: str,
    principal: dict = Depends(get_release_principal), redis=Depends(get_redis)):
    from harness.orchestrator.medical_report_export import MedicalReportExport
    try:
        data, format = await MedicalReportExport(redis).download(principal, workflow_id, artifact_id)
        extension = 'json' if format == 'json' else 'md'
        return Response(data, media_type='application/json' if format == 'json' else 'text/markdown',
            headers={'Content-Disposition': f'attachment; filename="{artifact_id}.{extension}"',
                     'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})
    except ReleaseError as exc:
        raise HTTPException(404 if str(exc) == 'ARTIFACT_NOT_FOUND' else 403 if str(exc) in
                            {'FORBIDDEN','APPROVER_REQUIRED'} else 409, str(exc)) from None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approved", "rejected"]


async def invoke(redis, principal, workflow_id, operation, *args):
    try:
        return await getattr(MedicalApprovalManager(redis), operation)(principal, workflow_id, *args)
    except ReleaseError as exc:
        code = str(exc)
        status = 503 if code in {"RELEASE_STORAGE_OR_DATA_INVALID", "SAFETY_AUDIT_UNAVAILABLE", "RELEASE_POLICY_OR_SAFETY_DENIED"} else 403 if code in {
            "FORBIDDEN", "APPROVER_REQUIRED", "SELF_APPROVAL_FORBIDDEN"} else 404 if code in {
            "WORKFLOW_NOT_FOUND", "RELEASE_NOT_FOUND"} else 409
        raise HTTPException(status, code) from None


@router.post("/{workflow_id}/releases", status_code=201)
async def request_release(workflow_id: str, principal: dict = Depends(get_release_principal), redis=Depends(get_redis)):
    return await invoke(redis, principal, workflow_id, "request_release")


@router.get("/{workflow_id}/releases/{request_id}")
async def release_status(workflow_id: str, request_id: str, principal: dict = Depends(get_release_principal), redis=Depends(get_redis)):
    return await invoke(redis, principal, workflow_id, "status", request_id)


@router.post("/{workflow_id}/releases/{request_id}/decision")
async def decide_release(workflow_id: str, request_id: str, body: Decision,
                         principal: dict = Depends(get_release_principal), redis=Depends(get_redis)):
    return await invoke(redis, principal, workflow_id, "decide", request_id, body.decision)


@router.get("/{workflow_id}/releases/{request_id}/report")
async def released_report(workflow_id: str, request_id: str, principal: dict = Depends(get_release_principal), redis=Depends(get_redis)):
    return await invoke(redis, principal, workflow_id, "published_report", request_id)


@router.post("/{workflow_id}/medical-feedback")
async def add_feedback(workflow_id: str, body: FeedbackInput,
                       idempotency_key: str = Header(alias="Idempotency-Key", min_length=1, max_length=128),
                       principal: dict = Depends(get_release_principal), redis=Depends(get_redis)):
    try:
        return await MedicalFeedbackChannel(redis).add(principal, workflow_id, idempotency_key, body)
    except ReleaseError as exc:
        raise HTTPException(503 if "STORAGE" in str(exc) or "UNAVAILABLE" in str(exc) else 403 if str(exc) == "FORBIDDEN" else 404 if str(exc) == "WORKFLOW_NOT_FOUND" else 409, str(exc)) from None


@router.get("/{workflow_id}/medical-feedback")
async def get_feedback(workflow_id: str, principal: dict = Depends(get_release_principal), redis=Depends(get_redis)):
    try:
        return await MedicalFeedbackChannel(redis).read_bound(principal, workflow_id)
    except ReleaseError as exc:
        raise HTTPException(503 if "STORAGE" in str(exc) or "UNAVAILABLE" in str(exc) else 403 if str(exc) == "FORBIDDEN" else 404, str(exc)) from None
