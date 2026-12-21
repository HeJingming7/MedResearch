"""Report-version release approval. No model, task resume or external publication."""
import hashlib
import json
from datetime import datetime, timezone, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict
from redis.exceptions import WatchError

from harness.orchestrator.hitl import HITLManager, ApprovalRequest
from harness.orchestrator.evidence import EvidenceStore, canonical
from harness.orchestrator.research_workflow import WorkflowRecord, workflow_key, tenant_scope


class ReleaseError(Exception):
    pass


class ReleaseRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    tenant_id: str
    workflow_id: str
    report_hash: str
    evidence_bundle_id: str
    evidence_content_hash: str
    requested_by: str
    approval: dict
    audit: list[dict]
    permission: dict | None = None


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def release_key(tenant, workflow, request):
    return f"harness:medical_release:v1:{tenant_scope(tenant)}:{digest([workflow, request])}"


class MedicalApprovalManager(HITLManager):
    """Reuse native ApprovalRequest/manager configuration, not its non-atomic writes.

    Approval, audit and permission share one JSON SET, avoiding partial multi-key
    audit/permission commits. WATCH also fences the workflow and evidence bytes.
    """
    async def _persist(self, req):
        raise ReleaseError("USE_ATOMIC_RELEASE_API")

    async def _snapshot(self, pipe, tenant, workflow):
        raw = await pipe.get(workflow_key(tenant, workflow))
        if raw is None:
            raise ReleaseError("WORKFLOW_NOT_FOUND")
        wf = WorkflowRecord.model_validate_json(raw)
        if wf.tenant_id != tenant or wf.workflow_id != workflow:
            raise ReleaseError("SCOPE_MISMATCH")
        if (wf.status != "completed" or wf.error or wf.mode != "pubmed" or not wf.include_analysis
                or not wf.submitted_by or not wf.analysis_run_id
                or wf.evidence_progress.get("review", {}).get("decision") != "approved"
                or not all(wf.evidence_progress.get(n, {}).get("complete") for n in ("research", "review", "analysis"))
                or any(wf.evidence_progress.get(n, {}).get("error") for n in ("research", "review", "analysis"))
                or not all(wf.subtasks.get(n, {}).get("status") == "completed" for n in ("research", "review", "analysis"))):
            raise ReleaseError("WORKFLOW_NOT_ELIGIBLE_OR_OWNER_UNKNOWN")
        report = wf.result["report"]
        if wf.target_papers is not None:
            from harness.orchestrator.paper_progress import update_paper_progress, coverage_metadata
            update_paper_progress(wf)
            if (wf.require_target and wf.target_met is not True
                    or wf.result.get("paper_coverage") != coverage_metadata(wf)):
                raise ReleaseError("PAPER_COVERAGE_MISMATCH")
        from harness.agents.analysis_agent import ResearchReport, validate_report_evidence
        bundle = await EvidenceStore(pipe).load_bundle(tenant_id=tenant, workflow_id=workflow, reference=wf.evidence_reference)
        parsed = ResearchReport.model_validate({k:v for k,v in report.items() if k != "review_notes"})
        report_bundle = bundle
        if wf.plan.get("subtasks", [{}])[0].get("metadata", {}).get("batch_isolation_version") == 1:
            from harness.agents.batch_scope import verify_review, view
            docs = verify_review(json.loads(wf.result["research"]), json.loads(wf.result["review"]),
                                 wf.evidence_progress["research"], wf.evidence_progress["review"], bundle)
            if wf.evidence_progress["analysis"]["processed_pmids"] != [d["pmid"] for d in docs]:
                raise ReleaseError("PAPER_COVERAGE_MISMATCH")
            report_bundle = view(bundle, docs)
            from harness.agents.analysis_batches import validate_coverage
            validate_coverage(parsed, report_bundle, {})
        validate_report_evidence(parsed, report_bundle, {})
        return wf, report, dict(tenant_id=tenant, workflow_id=workflow,
            report_hash=digest(report), evidence_bundle_id=bundle.evidence_bundle_id,
            evidence_content_hash=bundle.content_hash)

    async def request_release(self, principal, workflow):
        return await self._operate(principal, workflow, "create")

    async def decide(self, principal, workflow, request_id, decision):
        if decision not in {"approved", "rejected"}:
            raise ReleaseError("INVALID_DECISION")
        return await self._operate(principal, workflow, decision, request_id)

    async def status(self, principal, workflow, request_id):
        return await self._operate(principal, workflow, "status", request_id)

    async def published_report(self, principal, workflow, request_id):
        return await self._operate(principal, workflow, "publish", request_id)

    async def _operate(self, principal, workflow, action, request_id=None):
        from harness.orchestrator.medical_safety import record_denial
        try:
            return await self._operate_checked(principal, workflow, action, request_id)
        except ReleaseError as exc:
            if principal.get("tenant_id") and principal.get("sub"):
                try:
                    await record_denial(self._redis, principal, workflow, action, str(exc))
                except Exception:
                    raise ReleaseError("SAFETY_AUDIT_UNAVAILABLE") from None
            raise

    async def validate_publication(self, principal, workflow, request_id):
        """Read-only export gate; never changes approval, expiry or denial audit."""
        return await self._operate_checked(principal, workflow, "publish", request_id, read_only=True)

    async def _operate_checked(self, principal, workflow, action, request_id=None, *, read_only=False):
        if (principal.get("role") not in {"researcher", "medical_approver"}
                or not principal.get("sub") or not principal.get("tenant_id")):
            raise ReleaseError("FORBIDDEN")
        if action in {"approved", "rejected", "publish"} and principal["role"] != "medical_approver":
            raise ReleaseError("APPROVER_REQUIRED")
        tenant, actor = principal["tenant_id"], principal["sub"]
        for _ in range(4):
            try:
                async with self._redis.pipeline() as pipe:
                    await pipe.watch(workflow_key(tenant, workflow), EvidenceStore.key(tenant, workflow))
                    if action in {"create", "approved", "publish"}:
                        from harness.orchestrator.medical_safety import policy_key, check_release_policy
                        await pipe.watch(policy_key(tenant))
                        try:
                            await check_release_policy(pipe, tenant)
                        except Exception:
                            raise ReleaseError("RELEASE_POLICY_OR_SAFETY_DENIED") from None
                    wf, report, binding = await self._snapshot(pipe, tenant, workflow)
                    current_id = digest(binding)[:32]
                    if request_id is not None and request_id != current_id:
                        raise ReleaseError("VERSION_CHANGED")
                    key = release_key(tenant, workflow, current_id)
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    seconds, micros = await pipe.time()
                    now = datetime.fromtimestamp(seconds + micros / 1_000_000, timezone.utc)
                    changed = False
                    if raw is None:
                        if action != "create":
                            raise ReleaseError("RELEASE_NOT_FOUND")
                        req = ApprovalRequest(request_id=current_id, run_id=wf.analysis_run_id,
                            tenant_id=tenant, tool_name="medical_report_release", tool_args=binding,
                            reason="Publication permission only; not expert evidence verification",
                            created_at=now, expires_at=now + timedelta(seconds=self._ttl))
                        record = ReleaseRecord(**binding, requested_by=actor, approval=req.to_dict(),
                            audit=[dict(action="requested", actor=actor, at=now.isoformat())])
                        changed = True
                    else:
                        record = ReleaseRecord.model_validate_json(raw)
                        if any(getattr(record,k) != v for k,v in binding.items()):
                            raise ReleaseError("VERSION_CHANGED")
                        a = record.approval
                        if (set(a) != set(ApprovalRequest().to_dict()) or a["status"] not in {"pending", "approved", "rejected", "expired"}
                                or a["request_id"] != current_id or a["tenant_id"] != tenant
                                or a["run_id"] != wf.analysis_run_id or a["tool_args"] != binding
                                or not record.audit):
                            raise ReleaseError("CORRUPT_RELEASE")
                        # Native deserializer is permissive; validate timestamps before use.
                        for field in ("created_at", "expires_at"):
                            if datetime.fromisoformat(a[field]).tzinfo is None:
                                raise ReleaseError("CORRUPT_RELEASE")
                        req = ApprovalRequest.from_dict(a)
                    if action in {"approved", "rejected"} and actor in {wf.submitted_by, record.requested_by}:
                        raise ReleaseError("SELF_APPROVAL_FORBIDDEN")
                    if now >= req.expires_at and req.status in {"pending", "approved"}:
                        req.status = "expired"
                        record.permission = None
                        record.audit.append(dict(action="expired", actor="system", at=now.isoformat()))
                        changed = True
                    elif action in {"approved", "rejected"} and req.status != "expired":
                        if req.status == "pending":
                            req.status, req.resolved_by, req.resolved_at = action, actor, now
                            event = dict(action=action, actor=actor, at=now.isoformat())
                            record.audit.append(event)
                            record.permission = dict(**binding, actor=actor, at=now.isoformat()) if action == "approved" else None
                            changed = True
                        elif req.status != action or req.resolved_by != actor:
                            raise ReleaseError("DECISION_CONFLICT")
                    record.approval = req.to_dict()
                    # Permission is valid only with a matching decision audit in the same record.
                    if req.status == "approved":
                        expected = dict(**binding, actor=req.resolved_by, at=req.resolved_at.isoformat())
                        if (record.permission != expected or req.resolved_by in {wf.submitted_by, record.requested_by}
                                or dict(action="approved", actor=req.resolved_by, at=req.resolved_at.isoformat()) not in record.audit):
                            raise ReleaseError("AUDIT_OR_PERMISSION_INVALID")
                    elif record.permission is not None:
                        raise ReleaseError("AUDIT_OR_PERMISSION_INVALID")
                    pipe.multi()
                    if changed and not read_only:
                        pipe.set(key, record.model_dump_json())
                    else:
                        pipe.get(key)  # EXEC validates WATCH even on read/idempotent paths.
                    await pipe.execute()
                    if action in {"approved", "rejected", "publish"} and req.status == "expired":
                        raise ReleaseError("RELEASE_EXPIRED")
                    if action == "publish":
                        if req.status != "approved":
                            raise ReleaseError("RELEASE_NOT_APPROVED")
                        return dict(report=report, permission=record.permission,
                                    **({"paper_coverage": wf.result["paper_coverage"]} if wf.target_papers is not None else {}),
                                    notice="Release permission is not medical expert verification")
                    return record.model_dump()
            except WatchError:
                continue
            except ReleaseError:
                raise
            except Exception:
                raise ReleaseError("RELEASE_STORAGE_OR_DATA_INVALID") from None
        raise ReleaseError("RELEASE_CONCURRENT_UPDATE")
