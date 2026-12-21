"""Version-bound observations, isolated from model-consumed feedback streams."""
import json
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from redis.exceptions import WatchError
from harness.feedback.channel import FeedbackChannel, FeedbackEvent
from harness.orchestrator.medical_approval import MedicalApprovalManager, ReleaseError, digest
from harness.orchestrator.research_workflow import workflow_key, tenant_scope
from harness.orchestrator.evidence import EvidenceStore
from harness.orchestrator.medical_safety import RETENTION_SECONDS


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    feedback_type: Literal['comment', 'correction', 'score']
    content: str = Field(default='', max_length=4000)
    score: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode='after')
    def valid(self):
        if self.feedback_type == 'score':
            if self.score is None:
                raise ValueError('score required')
        elif not self.content.strip() or self.score is not None:
            raise ValueError('text required; score only for score feedback')
        return self


class MedicalFeedbackChannel(FeedbackChannel):
    """Reuse stream/event concepts, never the native Agent injection namespace.

    Bounded to 1000 events per workflow; no silent trim. Retention restarts on
    append, so every acknowledged new event has at least 30 days nominal TTL.
    """
    def _scope(self, tenant, workflow):
        return 'harness:medical_feedback:v1:' + tenant_scope(tenant) + ':' + digest(workflow)

    def _key(self, run_id):
        raise ReleaseError('BOUND_FEEDBACK_API_REQUIRED')

    async def add(self, principal, workflow, idempotency, body):
        return await self._audited(principal, workflow, "feedback_add", self._add, idempotency, body)

    async def _audited(self, principal, workflow, action, function, *args):
        from harness.orchestrator.medical_safety import record_denial
        try:
            return await function(principal, workflow, *args)
        except ReleaseError as exc:
            if principal.get('tenant_id') and principal.get('sub'):
                try:
                    await record_denial(self._redis, principal, workflow, action, str(exc))
                except Exception:
                    raise ReleaseError('SAFETY_AUDIT_UNAVAILABLE') from None
            raise

    async def _add(self, principal, workflow, idempotency, body):
        import re
        if not isinstance(body, FeedbackInput):
            raise ReleaseError('INVALID_FEEDBACK')
        if not re.fullmatch(r'[A-Za-z0-9._-]{1,128}', idempotency):
            raise ReleaseError('INVALID_FEEDBACK_KEY')
        self._identity(principal)
        tenant, actor = principal['tenant_id'], principal['sub']
        key = self._scope(tenant, workflow)
        event_id = digest([tenant, workflow, actor, idempotency])
        request_hash = digest(body.model_dump())
        for _ in range(4):
            try:
                async with self._redis.pipeline() as pipe:
                    await pipe.watch(key, workflow_key(tenant, workflow), EvidenceStore.key(tenant, workflow))
                    rows = await pipe.xrange(key)
                    for _, fields in rows:
                        event = self._decode(fields, tenant, workflow)
                        if event['event_id'] == event_id:
                            if event['request_hash'] != request_hash:
                                raise ReleaseError('FEEDBACK_IDEMPOTENCY_CONFLICT')
                            if await pipe.ttl(key) <= 0:
                                raise ReleaseError('FEEDBACK_RETENTION_INVALID')
                            pipe.multi(); pipe.get(workflow_key(tenant, workflow)); await pipe.execute()
                            return event
                    if len(rows) >= 1000:
                        raise ReleaseError('FEEDBACK_CAPACITY_REACHED')
                    wf, _, binding = await MedicalApprovalManager(self._redis)._snapshot(pipe, tenant, workflow)
                    seconds, micros = await pipe.time()
                    now = datetime.fromtimestamp(seconds + micros / 1_000_000, timezone.utc)
                    native = FeedbackEvent(feedback_id=event_id, run_id=wf.analysis_run_id,
                        type='score' if body.feedback_type == 'score' else 'correction' if body.feedback_type == 'correction' else 'hint',
                        content=body.content, score=body.score, source='authenticated_human', created_at=now)
                    event = dict(**binding, actor_id=actor, run_id=native.run_id,
                        feedback_type=body.feedback_type, content=native.content, score=native.score,
                        created_at=now.isoformat(), event_id=event_id, request_hash=request_hash,
                        schema_version=1, purpose='observation_only')
                    pipe.multi()
                    pipe.xadd(key, {'event': json.dumps(event, ensure_ascii=False)})
                    pipe.expire(key, RETENTION_SECONDS)
                    await pipe.execute()
                    return event
            except WatchError:
                continue
            except ReleaseError:
                raise
            except Exception:
                raise ReleaseError('FEEDBACK_STORAGE_OR_DATA_INVALID') from None
        raise ReleaseError('FEEDBACK_CONCURRENT_UPDATE')

    @staticmethod
    def _identity(principal):
        if (principal.get('role') not in {'researcher','medical_approver'}
                or not principal.get('sub') or not principal.get('tenant_id')):
            raise ReleaseError('FORBIDDEN')

    @staticmethod
    def _decode(fields, tenant, workflow):
        event = json.loads(fields.get('event', fields.get(b'event', '')))
        required = {'tenant_id','workflow_id','actor_id','run_id','report_hash','evidence_bundle_id',
                    'evidence_content_hash','feedback_type','content','score','created_at','event_id',
                    'request_hash','schema_version','purpose'}
        if (set(event) != required or event['tenant_id'] != tenant or event['workflow_id'] != workflow
                or event['schema_version'] != 1 or event['purpose'] != 'observation_only'):
            raise ReleaseError('CORRUPT_FEEDBACK')
        FeedbackInput.model_validate({k:event[k] for k in ('feedback_type','content','score')})
        for field in ('report_hash','evidence_content_hash','event_id','request_hash'):
            if not isinstance(event[field],str) or len(event[field]) != 64:
                raise ReleaseError('CORRUPT_FEEDBACK')
        return event

    async def read_bound(self, principal, workflow):
        return await self._audited(principal, workflow, "feedback_read", self._read_bound)

    async def _read_bound(self, principal, workflow):
        self._identity(principal)
        tenant=principal['tenant_id']
        try:
            # Historical feedback remains readable after report changes or evidence expiry.
            key=self._scope(tenant,workflow)
            rows=await self._redis.xrange(key)
            if rows and await self._redis.ttl(key) <= 0:
                raise ReleaseError('FEEDBACK_RETENTION_INVALID')
            if not rows:
                raw=await self._redis.get(workflow_key(tenant,workflow))
                if raw is None: raise ReleaseError('WORKFLOW_NOT_FOUND')
                data=json.loads(raw)
                if data.get('tenant_id') != tenant or data.get('workflow_id') != workflow:
                    raise ReleaseError('SCOPE_MISMATCH')
            return [self._decode(fields,tenant,workflow) for _,fields in rows]
        except ReleaseError:
            raise
        except Exception:
            raise ReleaseError('FEEDBACK_STORAGE_OR_DATA_INVALID') from None
