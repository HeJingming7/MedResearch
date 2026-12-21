"""Observation-only projections. Never copy free text or credentials."""
import hashlib
import json
import re
from harness.core.errors import FailureClass

ERROR_CODES = {e.value for e in FailureClass} | {'EXECUTION_ERROR', 'EVENT_DATA_INVALID'}


def identifier(value):
    if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{16,64}", value):
        return value
    return hashlib.sha256(str(value).encode()).hexdigest() if value else None


def payload(value):
    value = value if isinstance(value, dict) else {}
    result = {}
    for key in ('step', 'input_tokens', 'output_tokens', 'tool_calls', 'elapsed_seconds',
                'recovery_epoch', 'span_count', 'model_tool_requests', 'tool_executions',
                'tool_successes', 'tool_failures'):
        if type(value.get(key)) in (int, float):
            result[key] = value[key]
    for key in ('cached', 'is_error', 'complete'):
        if type(value.get(key)) is bool:
            result[key] = value[key]
    for key in ('workflow_id', 'operation_id', 'evidence_bundle_id', 'report_hash',
                'evidence_content_hash', 'execution_owner', 'tool_id'):
        if value.get(key):
            result[key] = identifier(value[key])
    if value.get('agent_type') in ('research', 'review', 'analysis', 'code', 'sql'):
        result['agent_type'] = value['agent_type']
    if value.get('error') or value.get('failure_class') or value.get('error_code'):
        code = value.get('failure_class') or value.get('error_code') or value.get('error')
        result['error_code'] = code if isinstance(code, str) and code in ERROR_CODES else 'EXECUTION_ERROR'
    return result


def event_fields(event):
    allowed = {'started', 'completed', 'failed', 'cancelled', 'interrupted', 'budget_exceeded',
               'run_end', 'step_start', 'step_end', 'tool_call', 'llm_call', 'token_delta',
               'feedback', 'evidence_batch_processed', 'node_reused', 'execution_started'}
    return dict(run_id=event.run_id, step=str(event.step),
                event_type=event.event_type if event.event_type in allowed else 'observation',
                payload=json.dumps(payload(event.payload)), timestamp=event.timestamp.isoformat())


def safe_span(span):
    """Called before Redis/JSONL writes AND when reading legacy spans."""
    span.input_preview = span.output_preview = ''
    span.error = span.error if span.error in ERROR_CODES else 'EXECUTION_ERROR' if span.error else None
    span.name = span.kind.value + ':' + (span.agent_type if span.agent_type in
        ('research', 'review', 'analysis', 'code', 'sql') else 'operation')
    span.metadata = payload(span.metadata)
    return span
