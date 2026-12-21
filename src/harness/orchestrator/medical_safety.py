"""Fail-closed release policy adapter; does not affect read-only PubMed tools."""
import inspect
import json
from datetime import datetime, timezone

from harness.safety.policies import HarnessPolicy, PolicyStore
from harness.safety.pipeline_factory import SafetyConfig, build_pipeline
from harness.orchestrator.research_workflow import tenant_scope

RETENTION_SECONDS = 30 * 86400
ACTION = 'medical_report_release'


def policy_key(tenant):
    return PolicyStore(None)._key(tenant)


async def check_release_policy(pipe, tenant):
    # Do not call PolicyStore.get: its fallback defaults are inappropriate here.
    raw = await pipe.get(policy_key(tenant))
    if raw is None:
        raise ValueError('missing policy')
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get('tenant_id') != tenant
            or not all(isinstance(data.get(k), list) and all(isinstance(x,str) for x in data[k])
                       for k in ('blocked_tools', 'hitl_required_for'))
            or not isinstance(data.get('custom_metadata'), dict)
            or data['custom_metadata'].get('medical_release_enabled') is not True):
        raise ValueError('invalid or disabled policy')
    policy = HarnessPolicy.from_dict(data)
    if policy.is_tool_blocked(ACTION) or not policy.requires_hitl(ACTION):
        raise ValueError('release policy denied')
    pipeline = build_pipeline('medical_release', SafetyConfig(allowed_tools=[ACTION],
        blocked_tools=policy.blocked_tools, injection_detect_input=False, pii_redact_output=False,
        loop_detection=False))
    result = pipeline.check_step({'tool_name': ACTION, 'args': {}})
    if inspect.isawaitable(result):
        result = await result
    if getattr(result, 'blocked', None) is not False:
        raise ValueError('safety component did not allow release')


async def record_denial(redis, principal, workflow, action, reason):
    # Only fixed application error codes; no exception text or request content.
    key = 'harness:medical_safety:v1:' + tenant_scope(principal['tenant_id'])
    event = dict(actor_id=principal['sub'], tenant_id=principal['tenant_id'], workflow_id=workflow,
                 action=action, reason=reason, created_at=datetime.now(timezone.utc).isoformat())
    async with redis.pipeline(transaction=True) as pipe:
        pipe.xadd(key, {'event': json.dumps(event)})
        pipe.expire(key, RETENTION_SECONDS)
        await pipe.execute()
