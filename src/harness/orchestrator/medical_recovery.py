"""Opt-in medical recovery. No automatic replay of an uncertain external call.

Checkpoints intentionally have no Redis TTL: expiry denies recovery, never
restores call allowance. Redis durability/backup remains a deployment concern.
"""
import asyncio
import copy
import hashlib
import json
import os
import socket
import subprocess
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime, timedelta

from redis.exceptions import WatchError

ACTIVE_RECOVERY = ContextVar("medical_recovery", default=None)


class RecoveryError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def enabled():
    return os.environ.get("HARNESS_MEDICAL_RECOVERY", "0") == "1"


def configuration(workflow):
    from harness.agents.medical_structured_output import review_configuration, analysis_configuration
    structured = review_configuration()
    analysis_structured = analysis_configuration()
    # No keys, credentials or model request content belong in this fingerprint.
    return digest({"workflow": {"mode": workflow.mode, "include_analysis": workflow.include_analysis,
        "request_hash": workflow.request_hash, "medical_enhancements": workflow.medical_enhancements,
        **({"call_controls": workflow.call_controls} if workflow.call_controls else {})},
        **({"review_structured": structured} if structured is not None else {}),
        **({"analysis_structured": analysis_structured} if analysis_structured is not None else {}),
        "environment": {k: os.environ.get(k, "") for k in (
        "HARNESS_RESEARCH_TOOL_CALLING", "HARNESS_RESEARCH_MCP",
        "DEEPSEEK_MODELS", "DEEPSEEK_BASE_URL", "DEFAULT_MODEL")}})


def checkpoint_key(tenant, workflow):
    return "harness:medical_recovery:v1:" + digest([tenant, workflow])


def seal(data):
    data = copy.deepcopy(data)
    data.pop("integrity_hash", None)
    data["integrity_hash"] = digest(data)
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


def decode(raw, tenant, workflow):
    try:
        data = json.loads(raw)
        signature = data.pop("integrity_hash")
        if (signature != digest(data) or data["schema_version"] != 1 or
                data["tenant_id"] != tenant or data["workflow_id"] != workflow):
            raise ValueError
        if datetime.fromisoformat(data["expires_at"]) <= datetime.now(UTC):
            raise ValueError
        if not isinstance(data["operations"], dict) or not isinstance(data["nodes"], dict):
            raise ValueError
        return data
    except (ValueError, TypeError, KeyError):
        raise RecoveryError("BLOCKED") from None


def initial_checkpoint(workflow):
    now = datetime.now(UTC)
    return dict(schema_version=1, tenant_id=workflow.tenant_id, workflow_id=workflow.workflow_id,
        plan_hash=digest(workflow.plan), config_fingerprint=configuration(workflow), provider_route=None,
        recovery_owner=None, recovery_epoch=0, recovery_status="SAFE_TO_RESUME",
        executor=None, nodes={}, operations={}, evidence_reference=None,
        evidence_content_hash=None, report_hash=None,
        created_at=now.isoformat(), expires_at=(now + timedelta(hours=24)).isoformat())


def executor_stopped(executor):
    """Local process absence, not a lease expiry or a user-supplied boolean.

An extant/reused PID and remote hosts are deliberately refused. No process is
signalled. RQ recovery must be submitted as a NEW administrative job.
"""
    if not executor or executor.get("host") != socket.gethostname():
        return False
    pid = executor.get("pid")
    if type(pid) is not int or pid <= 0:
        return False
    if os.name == "nt":
        result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
            "$ErrorActionPreference='Stop'; try { $processes = Get-Process; "
            f"if ($processes.Id -contains {pid}) {{ exit 1 }} else {{ exit 0 }}"
            " } catch { exit 2 }"],
            capture_output=True, timeout=10)
        return result.returncode == 0
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        pass
    return False


class MedicalRecovery:
    def __init__(self, redis, workflow):
        self.redis, self.workflow = redis, workflow
        self.key = checkpoint_key(workflow.tenant_id, workflow.workflow_id)
        self.owner, self.epoch = workflow.execution_owner, workflow.recovery_epoch

    async def read(self):
        data = decode(await self.redis.get(self.key), self.workflow.tenant_id, self.workflow.workflow_id)
        if (data["plan_hash"] != digest(self.workflow.plan) or
                data["config_fingerprint"] != configuration(self.workflow)):
            raise RecoveryError("BLOCKED")
        return data

    async def mutate(self, change):
        from harness.orchestrator.research_workflow import workflow_key, WorkflowRecord
        wk = workflow_key(self.workflow.tenant_id, self.workflow.workflow_id)
        for _ in range(5):
            async with self.redis.pipeline() as pipe:
                try:
                    await pipe.watch(self.key, wk)
                    data = decode(await pipe.get(self.key), self.workflow.tenant_id, self.workflow.workflow_id)
                    wf = WorkflowRecord.model_validate_json(await pipe.get(wk))
                    if (data["recovery_owner"] != self.owner or data["recovery_epoch"] != self.epoch or
                            wf.execution_owner != self.owner or wf.recovery_epoch != self.epoch or wf.status != "running"):
                        raise RecoveryError("BLOCKED")
                    change(data)
                    pipe.multi()
                    pipe.set(self.key, seal(data))
                    await pipe.execute()
                    return
                except WatchError:
                    continue
        raise RecoveryError("BLOCKED")

    async def check_operation(self, agent, kind, ordinal):
        data = await self.read()
        op = data["operations"].get(digest([self.workflow.workflow_id, agent, kind, ordinal]))
        if op:
            raise RecoveryError("UNCERTAIN" if op["state"] in {"reserved", "uncertain"} else "BLOCKED")

    async def call(self, agent, kind, ordinal, request, invoke):
        """Persist reservation before invoke; never replay, including SDK failure."""
        operation_id = digest([self.workflow.workflow_id, agent, kind, ordinal])
        now = datetime.now(UTC).isoformat()
        def reserve(data):
            if operation_id in data["operations"]:
                raise RecoveryError("UNCERTAIN" if data["operations"][operation_id]["state"] in
                    {"reserved", "uncertain"} else "BLOCKED")
            governance = getattr(self, "model_governance", None)
            if governance is not None and kind == "model":
                governance.reserve_call(data, operation_id, request)
            data["operations"][operation_id] = dict(operation_id=operation_id, agent=agent,
                kind=kind, generation=ordinal, request_hash=digest(request), state="reserved",
                result_ref=None, result_hash=None, created_at=now, updated_at=now)
        await self.mutate(reserve)
        try:
            governance = getattr(self, "model_governance", None)
            if governance is not None and kind == "model":
                await self.mutate(lambda data: governance.sent(data, operation_id))
            result = await invoke()
            value = asdict(result) if is_dataclass(result) else result
            # Results and completion marker are committed in the SAME checkpoint SET.
            # They are not logs and must remain inside the trusted Redis scope.
            result_hash = digest(value)
            def finish(data):
                op = data["operations"][operation_id]
                if op["state"] != "reserved":
                    raise RecoveryError("BLOCKED")
                op.update(state="failed_known" if getattr(result, "is_error", False) else "completed",
                    result=value, result_ref=f"{self.key}#operations/{operation_id}/result",
                    result_hash=result_hash, updated_at=datetime.now(UTC).isoformat())
                if governance is not None and kind == "model":
                    governance.settle(data, operation_id, result)
            await self.mutate(finish)
            return result
        except (Exception, asyncio.CancelledError) as exc:
            def uncertain(data):
                not_sent = getattr(exc, "not_sent", False)
                known_failure = getattr(exc, "known_failure", False)
                data["operations"][operation_id]["state"] = "not_sent" if not_sent else "failed_known" if known_failure else "uncertain"
                data["recovery_status"] = "BLOCKED" if not_sent or known_failure else "UNCERTAIN"
            try:
                await self.mutate(uncertain)
            except Exception:
                pass  # reserved remains fail-closed if Redis/ownership was lost
            raise

    async def bind_route(self, providers):
        """Freeze actual provider/model routing, without retaining credentials."""
        route = [[entry.provider.provider_name, entry.provider.model, entry.priority, entry.enabled]
                 for entry in providers]
        def bind(data):
            if data["provider_route"] is not None and data["provider_route"] != route:
                raise RecoveryError("BLOCKED")
            data["provider_route"] = route
        await self.mutate(bind)

    async def save_node(self, record):
        if record.status != "completed":
            return
        wf = self.workflow
        value = json.loads(record.to_json())
        def save(data):
            data["nodes"][record.agent_type] = dict(run_id=record.run_id, status="completed",
                run=value, result_hash=digest(value), progress=copy.deepcopy(wf.evidence_progress.get(record.agent_type, {})))
            data["evidence_reference"] = copy.deepcopy(wf.evidence_reference)
            data["evidence_content_hash"] = (wf.evidence_reference or {}).get("content_hash")
            if record.agent_type == "analysis":
                data["report_hash"] = digest(json.loads(record.result["output"]))
        await self.mutate(save)

    async def reusable(self, runner):
        """Validate every completed prefix node; incomplete started nodes are blocked."""
        from harness.orchestrator.evidence import EvidenceStore
        from harness.agents.pubmed_workflow import _parse_research_response, prepare_review_claims, build_review_request
        from harness.agents.review_protocol import evaluate_review
        from harness.agents.analysis_agent import ResearchReport, validate_report_evidence
        data = await self.read()
        if (data["evidence_reference"] != self.workflow.evidence_reference or
                data["evidence_content_hash"] != (data["evidence_reference"] or {}).get("content_hash")):
            raise RecoveryError("BLOCKED")
        operations = data["operations"]
        if any(data.get(k, {}).get("state") in {"RESERVED", "SENT", "UNCERTAIN"} for k in ("review_regeneration", "analysis_regeneration")):
            raise RecoveryError("UNCERTAIN")
        if any(op["state"] in {"reserved", "uncertain"} for op in operations.values()):
            raise RecoveryError("UNCERTAIN")
        for op in operations.values():
            if op["state"] != "completed" or op.get("result_hash") != digest(op.get("result")):
                raise RecoveryError("BLOCKED")
        # A completed retrieval may have saved evidence before its publish callback
        # crashed. Verify that existing bundle; never repeat retrieval. Intra-node
        # continuation is deliberately unsupported, so stop after verification.
        saved_retrievals = [op for op in operations.values() if op["kind"] == "pubmed"]
        if not data["evidence_reference"] and saved_retrievals:
            for op in saved_retrievals:
                reference = op["result"]["data"]["evidence_reference"]
                await EvidenceStore(self.redis).load_bundle(tenant_id=self.workflow.tenant_id,
                    workflow_id=self.workflow.workflow_id, reference=reference)
            raise RecoveryError("BLOCKED")
        bundle = None
        if data["evidence_reference"]:
            bundle = await EvidenceStore(self.redis).load_bundle(tenant_id=self.workflow.tenant_id,
                workflow_id=self.workflow.workflow_id, reference=data["evidence_reference"])
            if not bundle.documents or bundle.missing_pmids:
                raise RecoveryError("BLOCKED")
            retrieval = [op for op in operations.values() if op["kind"] == "pubmed"]
            if len(retrieval) != 1 or retrieval[0]["result"]["data"]["evidence_reference"] != data["evidence_reference"]:
                raise RecoveryError("BLOCKED")
        result, research = {}, None
        missing = False
        for name in self.workflow.subtasks:
            node = data["nodes"].get(name)
            if not node:
                missing = True
                if getattr(self.workflow, name + "_run_id") or any(op["agent"] == name for op in operations.values()):
                    raise RecoveryError("BLOCKED")
                continue
            if missing or not bundle or node["result_hash"] != digest(node["run"]):
                raise RecoveryError("BLOCKED")
            run = await runner.get_run(node["run_id"])
            if (not run or digest(json.loads(run.to_json())) != node["result_hash"] or run.status != "completed"
                    or run.tenant_id != self.workflow.tenant_id or run.agent_type != name
                    or run.metadata.get("workflow_id") != self.workflow.workflow_id
                    or not (run.result or {}).get("success")
                    or not any(op["agent"] == name and op["kind"] == "model" for op in operations.values())):
                raise RecoveryError("BLOCKED")
            output = json.loads(run.result["output"])
            progress = node["progress"]
            if progress != self.workflow.evidence_progress.get(name):
                raise RecoveryError("BLOCKED")
            if name == "analysis":
                from harness.agents.analysis_structured_output import validate_analysis_journal
                validate_analysis_journal(progress, operations, data, bundle, output,
                    json.loads(data["nodes"]["review"]["run"]["result"]["output"]))
            if self.workflow.plan["subtasks"][0]["metadata"].get("batch_isolation_version") == 1:
                from harness.agents.batch_scope import verify_research, verify_review, view
                if not progress.get("complete") or progress.get("error"):
                    raise RecoveryError("BLOCKED")
                attempts = progress.get("batch_attempts", []) if name != "analysis" else progress.get("batches", [])
                for attempt in attempts:
                    operation = operations.get(attempt.get("model_operation_id"))
                    if (not operation or operation["agent"] != name or operation["kind"] != "model"
                            or operation["state"] != "completed"
                            or operation["result"]["content"] != attempt.get("response")):
                        raise RecoveryError("BLOCKED")
                if name == "research":
                    verify_research(output, progress, bundle)
                    research = output
                elif name == "review":
                    verify_review(research, output, data["nodes"]["research"]["progress"], progress, bundle)
                else:
                    review_output = json.loads(data["nodes"]["review"]["run"]["result"]["output"])
                    docs = verify_review(research, review_output, data["nodes"]["research"]["progress"],
                                         data["nodes"]["review"]["progress"], bundle)
                    if progress["processed_pmids"] != [d["pmid"] for d in docs]:
                        raise RecoveryError("BLOCKED")
                    report = ResearchReport.model_validate({k:v for k,v in output.items() if k != "review_notes"})
                    validate_report_evidence(report, view(bundle, docs), {})
                    if digest(output) != data["report_hash"]:
                        raise RecoveryError("BLOCKED")
                result[name] = run
                continue
            pmids = [d["pmid"] for d in bundle.documents]
            if not progress.get("complete") or progress.get("error") or progress.get("processed_pmids") != pmids:
                raise RecoveryError("BLOCKED")
            if name == "research":
                if output.get("error") or not output.get("complete"):
                    raise RecoveryError("BLOCKED")
                _parse_research_response(json.dumps({"analyses": output["analyses"]}), {})
                research = prepare_review_claims(output, bundle.documents)["analyses"]
                build_review_request({"documents": bundle.documents}, research, {})
            elif name == "review":
                if (output.get("decision") != "approved" or progress.get("decision") != "approved"
                        or not output.get("complete") or output.get("error") or output.get("processed_pmids") != pmids):
                    raise RecoveryError("BLOCKED")
                covered = []
                raw_batches = sorted((op for op in operations.values() if op["agent"] == "review"
                    and op["kind"] == "model"), key=lambda op: op["generation"])
                attempts = progress.get("batch_attempts", [])
                structured_attempts = bool(attempts) and all(a.get("structured_output") for a in attempts)
                if structured_attempts:
                    raw_batches = []
                    for attempt in attempts:
                        operation = operations.get(attempt.get("model_operation_id"))
                        if (not operation or operation["agent"] != "review" or operation["state"] != "completed"
                                or operation["result"]["content"] != attempt.get("response")):
                            raise RecoveryError("BLOCKED")
                        raw_batches.append(operation)
                if len(raw_batches) != len(output["reviews"]):
                    raise RecoveryError("BLOCKED")
                for index, (batch, operation) in enumerate(zip(output["reviews"], raw_batches)):
                    ids = batch["reviewed_pmids"]
                    claims = [a for a in research if a["pmid"] in ids]
                    docs = [d for d in bundle.documents if d["pmid"] in ids]
                    if structured_attempts:
                        from harness.agents.medical_structured_output import validated_review_attempt
                        value = validated_review_attempt(attempts[index])
                    else:
                        value = json.loads(operation["result"]["content"])
                    audit = evaluate_review(value, claims, docs, None)
                    if audit["status"] != "approved":
                        raise RecoveryError("BLOCKED")
                    covered.extend(ids)
                if covered != pmids:
                    raise RecoveryError("BLOCKED")
            else:
                report = ResearchReport.model_validate({k: v for k, v in output.items() if k != "review_notes"})
                validate_report_evidence(report, bundle, {})
                if digest(output) != data["report_hash"]:
                    raise RecoveryError("BLOCKED")
            result[name] = run
        if self.workflow.status == "completed":
            if (data["recovery_status"] != "COMPLETED" or len(result) != len(self.workflow.subtasks)
                    or any(self.workflow.result.get(name) != run.result["output"] for name, run in result.items())
                    or "analysis" in result and self.workflow.result.get("report") != json.loads(result["analysis"].result["output"])):
                raise RecoveryError("BLOCKED")
        return result


async def acquire(redis, workflow, owner, *, resume=False):
    """Atomically claim checkpoint AND workflow. Original jobs are never requeued."""
    from harness.orchestrator.research_workflow import WorkflowRecord, workflow_key
    wk = workflow_key(workflow.tenant_id, workflow.workflow_id)
    ck = checkpoint_key(workflow.tenant_id, workflow.workflow_id)
    async with redis.pipeline() as pipe:
        try:
            await pipe.watch(wk, ck)
            current = WorkflowRecord.model_validate_json(await pipe.get(wk))
            data = decode(await pipe.get(ck), current.tenant_id, current.workflow_id)
            if (current.recovery_version != 1 or data["plan_hash"] != digest(current.plan)
                    or data["config_fingerprint"] != configuration(current)):
                raise RecoveryError("BLOCKED")
            if resume:
                if any(data.get(k, {}).get("state") in {"RESERVED", "SENT", "UNCERTAIN"} for k in ("review_regeneration", "analysis_regeneration")):
                    raise RecoveryError("UNCERTAIN")
                if current.recovery_epoch != workflow.recovery_epoch:
                    raise RecoveryError("BLOCKED")
                if current.status == "completed":
                    raise RecoveryError("COMPLETED")
                if current.status not in {"running", "interrupted"} or not executor_stopped(data["executor"]):
                    raise RecoveryError("BLOCKED")
                if any(op["state"] in {"reserved", "uncertain"} for op in data["operations"].values()):
                    data["recovery_status"] = "UNCERTAIN"
                    pipe.multi()
                    pipe.set(ck, seal(data))
                    await pipe.execute()
                    raise RecoveryError("UNCERTAIN")
            elif current.status != "queued" or data["recovery_owner"] is not None:
                raise RecoveryError("BLOCKED")
            data.setdefault("execution_history", []).append(dict(owner=data["recovery_owner"],
                epoch=data["recovery_epoch"], status=data["recovery_status"]))
            data.update(recovery_owner=owner, recovery_epoch=data["recovery_epoch"] + 1,
                recovery_status="SAFE_TO_RESUME", executor=dict(host=socket.gethostname(), pid=os.getpid()))
            current.execution_owner, current.recovery_epoch = owner, data["recovery_epoch"]
            current.status = "running"
            current.started_at = current.started_at or datetime.now(UTC)
            pipe.multi()
            pipe.set(wk, current.model_dump_json())
            pipe.set(ck, seal(data))
            await pipe.execute()
            return current
        except WatchError:
            raise RecoveryError("BLOCKED") from None
