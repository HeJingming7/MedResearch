"""Read-only, allowlisted projections; never infer completion from telemetry."""
import json
from collections import Counter
from datetime import datetime, timezone

from harness.observability.safe_payload import identifier
from harness.orchestrator.research_workflow import WorkflowRecord, workflow_key, tenant_scope
from harness.orchestrator.runner import AgentRunner
from harness.orchestrator.evidence import EvidenceStore
from harness.orchestrator.medical_approval import ReleaseError, ReleaseRecord, digest
from harness.orchestrator.medical_recovery import checkpoint_key, decode, configuration, digest as recovery_digest
from harness.orchestrator.medical_call_controls import _unpack

STATES = {'pending', 'queued', 'running', 'completed', 'failed', 'partial_failed', 'interrupted',
          'skipped', 'cancelled', 'budget_exceeded', 'approved', 'rejected', 'expired', 'needs_clarification'}
OPERATIONS = {'admitted', 'sending', 'not_sent', 'reserved', 'completed', 'failed_known', 'uncertain'}


def status(value):
    return value if value in STATES else 'unknown'


async def record_reuse(redis, workflow, run):
    try:
        key = 'harness:medical_reuse:v1:' + digest([workflow.tenant_id, workflow.workflow_id])
        await redis.sadd(key, json.dumps(dict(run_id=run.run_id, agent=run.agent_type,
            owner=workflow.execution_owner, epoch=workflow.recovery_epoch), sort_keys=True))
    except Exception:
        pass  # telemetry cannot affect the recovery decision


async def observe(redis, recorder, tenant, workflow_id, principal=None):
    raw = await redis.get(workflow_key(tenant, workflow_id))
    if not raw:
        raise ReleaseError('WORKFLOW_NOT_FOUND')
    wf = WorkflowRecord.model_validate_json(raw)
    if wf.tenant_id != tenant or wf.workflow_id != workflow_id:
        raise ReleaseError('WORKFLOW_NOT_FOUND')
    out = dict(workflow_id=wf.workflow_id, rq_job_id=wf.rq_job_id, status=wf.status,
               consistency='consistent', agents=[], evidence={'availability': 'unavailable'},
               recovery={'availability': 'unavailable'}, controls={'availability': 'unavailable'},
               release={'availability': 'restricted'}, feedback={'availability': 'restricted'})
    runner = AgentRunner(redis, lambda _: None)
    for position, name in enumerate(('research', 'review', 'analysis')):
        run_id = getattr(wf, name + '_run_id')
        item = dict(agent=name, planned_order=position + 1, run_id=run_id,
                    workflow_status=status(wf.subtasks.get(name, {}).get('status')),
                    trace={'availability': 'unavailable'}, sse={'availability': 'unavailable'})
        try:
            run = await runner.get_run(run_id) if run_id else None
            if run is None:
                item['run_status'] = 'unavailable'
                if run_id or item['workflow_status'] == 'completed':
                    if out['consistency'] != 'inconsistent': out['consistency'] = 'unknown'
            elif run.tenant_id != tenant or run.metadata.get('workflow_id') != wf.workflow_id:
                item['run_status'] = 'inconsistent'; out['consistency'] = 'inconsistent'
            else:
                item.update(run_status=status(run.status), started_at=run.started_at.isoformat() if run.started_at else None,
                            completed_at=run.completed_at.isoformat() if run.completed_at else None)
                if run.status != item['workflow_status']:
                    out['consistency'] = 'inconsistent'
                trace = await recorder.get_trace(run_id) if recorder else None
                if trace and all(s.tenant_id == tenant and s.run_id == run_id for s in trace.spans):
                    item['trace'] = dict(availability='available', trace_id=trace.trace_id,
                        span_count=trace.span_count, status=trace.status.value,
                        input_tokens=trace.total_input_tokens, output_tokens=trace.total_output_tokens)
                    expected = 'ok' if run.status == 'completed' else 'error' if run.status in {'failed', 'interrupted'} else 'running'
                    if trace.status.value != expected:
                        item['trace']['consistency'] = 'inconsistent'
                count = await redis.xlen(f'harness:events:{run_id}')
                item['sse'] = dict(availability='available' if count else 'unavailable', retained_events=count)
        except Exception:
            item['availability'] = 'unavailable'
            if out['consistency'] != 'inconsistent': out['consistency'] = 'unknown'
        progress = wf.evidence_progress.get(name, {})
        item['business'] = dict(complete=progress.get('complete') is True,
                                decision=status(progress.get('decision')), has_error=bool(progress.get('error')))
        out['agents'].append(item)
    out['execution_order'] = [a['agent'] for a in sorted(
        (a for a in out['agents'] if a.get('started_at')), key=lambda a: a['started_at'])]
    try:
        bundle = await EvidenceStore(redis).load_bundle(tenant_id=tenant, workflow_id=workflow_id, reference=wf.evidence_reference)
        out['evidence'] = dict(availability='available', evidence_bundle_id=bundle.evidence_bundle_id,
            content_hash=bundle.content_hash, source=bundle.source, scope='metadata_and_abstracts',
            review_decision=status(wf.evidence_progress.get('review', {}).get('decision')),
            auxiliary_pdf_memory_status='unreviewed')
    except Exception:
        pass
    try:
        cp = decode(await redis.get(checkpoint_key(tenant, workflow_id)), tenant, workflow_id)
        state = cp['recovery_status'] if cp['recovery_status'] in {'SAFE_TO_RESUME','UNCERTAIN','BLOCKED','COMPLETED'} else 'unknown'
        out['recovery'] = dict(availability='available', status=state, owner=identifier(cp['recovery_owner']),
            epoch=cp['recovery_epoch'], operations=dict(Counter(o['state'] if o['state'] in OPERATIONS else 'unknown' for o in cp['operations'].values())))
        out['recovery']['previous_executions'] = [dict(owner=identifier(x.get('owner')), epoch=x.get('epoch'))
            for x in cp.get('execution_history', [])]
        reused = await redis.smembers('harness:medical_reuse:v1:' + digest([tenant, workflow_id]))
        out['recovery']['reused_nodes'] = [dict(run_id=identifier(x['run_id']), epoch=x['epoch'])
            for x in map(json.loads, reused)]
        if (cp['recovery_owner'] != wf.execution_owner or cp['recovery_epoch'] != wf.recovery_epoch or
                cp['plan_hash'] != recovery_digest(wf.plan) or cp['config_fingerprint'] != configuration(wf) or
                wf.status == 'completed' and any(o['state'] in {'reserved','uncertain'} for o in cp['operations'].values())):
            out['consistency'] = 'inconsistent'
        if cp.get('evidence_content_hash') and cp['evidence_content_hash'] != (wf.evidence_reference or {}).get('content_hash'):
            out['consistency'] = 'inconsistent'
        for name, node in cp['nodes'].items():
            if name not in {'research','review','analysis'}:
                out['consistency'] = 'inconsistent'; continue
            current = await runner.get_run(node['run_id'])
            if (node['run_id'] != getattr(wf, name + '_run_id') or current is None or
                    node['result_hash'] != recovery_digest(node['run']) or
                    node['result_hash'] != recovery_digest(json.loads(current.to_json()))):
                out['consistency'] = 'inconsistent'
    except Exception:
        if wf.recovery_version and out['consistency'] != 'inconsistent': out['consistency'] = 'unknown'
    # Shared resources are addressed by trusted tenant. Never scan or disclose other tenants' ledgers.
    resources = []
    if wf.call_controls:
        resource_keys = await redis.smembers('harness:medical_observation_resources:v1:' + digest([tenant, workflow_id]))
        for resource in resource_keys:
            try:
                from harness.orchestrator.medical_call_controls import MedicalCallControls
                resource = resource.decode() if isinstance(resource, bytes) else resource
                resource_key = MedicalCallControls(redis, tenant, workflow_id, wf.call_controls).key(resource)
                data = _unpack(await redis.get(resource_key))
                if data['config'] != recovery_digest(wf.call_controls):
                    resources.append({'availability':'inconsistent'}); continue
                ops = [o for o in data['operations'].values() if o['workflow'] == workflow_id]
                resources.append(dict(resource_id=identifier(resource_key),
                    operations=dict(Counter(o['state'] if o['state'] in OPERATIONS else 'unknown' for o in ops)),
                    denial_reasons=dict(Counter(o['reason'] for o in ops if o.get('state') == 'not_sent' and
                        o.get('reason') in {'RATE_LIMITED', 'CIRCUIT_OPEN'})),
                    send_boundary_count=sum(o.get('sent_at') is not None for o in ops),
                    kind='HTTP_request' if resource.startswith('http:') else 'logical_operation' if resource.startswith('logical:') else 'provider_attempt',
                    breaker='HALF_OPEN' if data['probe'] else 'OPEN' if data['open_until'] else 'CLOSED'))
            except Exception:
                resources.append({'availability': 'unavailable'})
        out['controls'] = dict(availability='available' if resources else 'unavailable', resources=resources,
            actual_remote_receipt='unknown', counts_are_not_additive=True)
    cache = wf.evidence_progress.get('research', {}).get('cache', [])
    out['cache'] = dict(reused=sum(c.get('state') == 'cache_reused' for c in cache),
        validated_writes=sum(c.get('state') == 'validated_cache_write' for c in cache))
    # No actor IDs or feedback text. Role is established only by the signed-human dependency.
    if principal and principal.get('tenant_id') == tenant and principal.get('role') == 'medical_approver':
        records = []
        async for key in redis.scan_iter(match='harness:medical_release:v1:' + tenant_scope(tenant) + ':*'):
            try:
                release = ReleaseRecord.model_validate_json(await redis.get(key))
                if release.workflow_id != workflow_id or release.tenant_id != tenant: continue
                value = status(release.approval['status'])
                if datetime.fromisoformat(release.approval['expires_at']) <= datetime.now(timezone.utc): value = 'expired'
                records.append(dict(request_id=release.approval['request_id'], status=value,
                    report_hash=release.report_hash, evidence_content_hash=release.evidence_content_hash,
                    version_matches_current=(release.report_hash == digest((wf.result or {}).get('report')) and
                        release.evidence_content_hash == (wf.evidence_reference or {}).get('content_hash'))))
            except Exception:
                records.append({'status':'unavailable'})
        out['release'] = dict(availability='available', versions=records)
        from harness.orchestrator.medical_feedback import MedicalFeedbackChannel
        out['feedback'] = dict(availability='available', count=await redis.xlen(MedicalFeedbackChannel(redis)._scope(tenant,workflow_id)))
    return out
